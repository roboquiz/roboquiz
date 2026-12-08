from io import BytesIO
import json
import time
import urllib.error

from pyrualean_forecast.gateway import GatewayTransport, ENDPOINT, MODEL


def test_diagnosed_8192_conflict_retries_identical_parameters_but_other_400_does_not(tmp_path):
    key=tmp_path/'key';key.write_text('GATEWAY_API_KEY=fixture-private-key\n')
    old=tmp_path/'ledger';old.mkdir();local=tmp_path/'local.json'
    initial=dict(requests=0,development_requests=0,input_tokens=0,output_tokens=0,unknown_usage_requests=0,
                 unreported_input_reserve=0,unreported_output_reserve=0,pending_input=0,pending_output=0)
    (old/'api_usage.json').write_text(json.dumps(initial));local.write_text(json.dumps(dict(initial,pending={})))
    t=GatewayTransport(tmp_path/'requests',key_file=key,usage_root=old,local_usage=local,
                       deadline=time.time()+60,slot_dir=tmp_path/'slots')
    bodies=[]
    class Opener:
        def open(self,request,timeout):
            bodies.append(request.data)
            if len(bodies) in (1,2,3):
                raise urllib.error.HTTPError(ENDPOINT,400,'bad',{},BytesIO(b'max_tokens 8192 above maximum 4096 code 4000008'))
            response=BytesIO(json.dumps(dict(model='OFFLINE_FIXTURE',choices=[dict(message=dict(content='12'))],
                         usage=dict(prompt_tokens=10,completion_tokens=1))).encode())
            response.status=200
            return response
    t.opener=Opener()
    body=dict(model=MODEL,messages=[dict(role='user',content='fixture')],max_tokens=8192,reasoning_effort='high')
    assert [t(ENDPOINT,body,10)[0] for _ in range(4)]==[503,503,400,200]
    assert len(set(bodies))==1
    responses=[json.loads(x.read_text()) for x in (tmp_path/'requests').glob('response*.json')]
    assert sum(x['status']==400 for x in responses)==3
    assert json.loads((old/'api_usage.json').read_text())['requests']==4
    assert all('fixture-private-key' not in x.read_text() for x in (tmp_path/'requests').glob('*.json'))


def test_empty_and_repeated_reasoning_only_turns_are_passed_back(tmp_path):
    key=tmp_path/'key';key.write_text('GATEWAY_API_KEY=fixture-private-key\n')
    old=tmp_path/'ledger';old.mkdir();local=tmp_path/'local.json'
    initial=dict(requests=0,development_requests=0,input_tokens=0,output_tokens=0,unknown_usage_requests=0,
                 unreported_input_reserve=0,unreported_output_reserve=0,pending_input=0,pending_output=0)
    (old/'api_usage.json').write_text(json.dumps(initial));local.write_text(json.dumps(dict(initial,pending={})))
    t=GatewayTransport(tmp_path/'requests',key_file=key,usage_root=old,local_usage=local,
                       deadline=time.time()+60,slot_dir=tmp_path/'slots')
    tool=dict(id='exact_tool_id',type='function',function=dict(name='python',arguments='{}'))
    answers=[dict(content='',reasoning_content='',tool_calls=[tool]),
             dict(content='',reasoning_content='actual provider reasoning A'),
             dict(content='',reasoning_content='actual provider reasoning B'),dict(content='done')]
    bodies=[]
    class Opener:
        def open(self,request,timeout):
            bodies.append(json.loads(request.data))
            response=BytesIO(json.dumps(dict(model='OFFLINE_FIXTURE',choices=[dict(message=answers[len(bodies)-1])],
                         usage=dict(prompt_tokens=10,completion_tokens=1))).encode())
            response.status=200;return response
    t.opener=Opener()
    body=dict(model=MODEL,messages=[dict(role='user',content='fixture')],max_tokens=8192,reasoning_effort='high')
    for i in range(4):
        assert t(ENDPOINT,body,10)[0]==200
        if i<3:
            m=dict(role='assistant',content='')
            if i==0:m['tool_calls']=[tool]
            body['messages'].append(m)
    assistant=[m for m in bodies[-1]['messages'] if m['role']=='assistant']
    assert [m['reasoning_content'] for m in assistant]==['','actual provider reasoning A','actual provider reasoning B']
    assert all('reasoning_content' not in m for m in body['messages'])


def _ledger_dir(tmp_path):
    old=tmp_path/'ledger';old.mkdir(exist_ok=True)
    initial=dict(requests=0,development_requests=0,input_tokens=0,output_tokens=0,unknown_usage_requests=0,
                 unreported_input_reserve=0,unreported_output_reserve=0,pending_input=0,pending_output=0)
    (old/'api_usage.json').write_text(json.dumps(initial))
    local=tmp_path/'local.json';local.write_text(json.dumps(dict(initial,pending={})))
    return old,local


class _Opener:
    def __init__(self,model='deepseek-v4-1-flash-economy-261017',statuses=None):
        self.model=model;self.statuses=list(statuses or []);self.bodies=[]
    def open(self,request,timeout):
        self.bodies.append(json.loads(request.data))
        if self.statuses:
            code=self.statuses.pop(0)
            if code!=200:
                raise urllib.error.HTTPError(request.full_url,code,'limited',{},BytesIO(b'{"error":{"code":"ModelAccountTpmRateLimitExceeded"}}'))
        response=BytesIO(json.dumps(dict(model=self.model,choices=[dict(message=dict(content='ok',reasoning_content='r'))],
                     usage=dict(prompt_tokens=10,completion_tokens=1))).encode())
        response.status=200
        return response


def test_ark_route_reads_env_credential_and_keeps_its_own_ledger_slots_and_audit(tmp_path):
    from pyrualean_forecast.gateway import ROUTES
    old,local=_ledger_dir(tmp_path)
    env=tmp_path/'ark.env'
    env.write_text('ARK_API_KEY=fixture-ark-secret\nARK_BASE_URL=https://ark.cn-beijing.volces.com/api/v3\nARK_MODEL=ep-20261104152454-pqwh6\n')
    t=GatewayTransport(tmp_path/'requests',route='ark',key_file=env,usage_root=old,local_usage=local,deadline=time.time()+60,slot_dir=tmp_path/'slots_ark')
    assert t.endpoint==ROUTES['ark']['endpoint'] and t.model=='ep-20261104152454-pqwh6' and t.key=='fixture-ark-secret'
    assert json.loads((tmp_path/'slots_ark'/'limit.json').read_text())['max_inflight']==6
    t.opener=_Opener()
    body=dict(model=t.model,messages=[dict(role='user',content='fixture')],max_tokens=8192,reasoning_effort='high')
    status,answer=t(t.endpoint,body,10)
    assert status==200 and answer['model'].startswith('deepseek-v4-1-flash')
    ledger=json.loads((old/'api_usage_ark.json').read_text())
    assert ledger['requests']==1 and ledger['input_tokens']==10 and ledger['route']=='ark'
    assert json.loads((old/'api_usage.json').read_text())['requests']==0          # the gateway ledger is untouched
    audit=[json.loads(l) for l in (old/'api_audit_ark.jsonl').read_text().splitlines()]
    assert audit[0]['route']=='ark' and audit[0]['requested_model']=='ep-20261104152454-pqwh6' and not (old/'api_audit.jsonl').exists()
    assert all('fixture-ark-secret' not in x.read_text() for x in (tmp_path/'requests').glob('*.json'))
    assert t.opener.bodies[0]['model']=='ep-20261104152454-pqwh6'
    import pytest
    with pytest.raises(ValueError):
        t(ENDPOINT,dict(body,model=MODEL),10)    # the gateway endpoint/model are not this route


def test_ark_route_rejects_mismatched_credential_file_and_unexpected_deployment(tmp_path):
    import pytest
    old,local=_ledger_dir(tmp_path)
    bad=tmp_path/'bad.env';bad.write_text('ARK_API_KEY=fixture-ark-secret-4\nARK_BASE_URL=https://other.example/api/v3\n')
    with pytest.raises(ValueError):
        GatewayTransport(tmp_path/'r1',route='ark',key_file=bad,usage_root=old,local_usage=local,deadline=time.time()+60,slot_dir=tmp_path/'s1')
    env=tmp_path/'ark.env';env.write_text('ARK_API_KEY=fixture-ark-secret-3\n')
    t=GatewayTransport(tmp_path/'r2',route='ark',key_file=env,usage_root=old,local_usage=local,deadline=time.time()+60,slot_dir=tmp_path/'s2')
    t.opener=_Opener(model='some-other-deployment')
    body=dict(model=t.model,messages=[dict(role='user',content='fixture')],max_tokens=8192)
    with pytest.raises(RuntimeError):
        t(t.endpoint,body,10)
    with pytest.raises(ValueError):
        GatewayTransport(tmp_path/'r3',route='nowhere',key_file=env,usage_root=old,local_usage=local,deadline=time.time()+60,slot_dir=tmp_path/'s3')


def test_ark_rate_limit_is_returned_as_429_for_the_runtime_to_wait_out(tmp_path):
    old,local=_ledger_dir(tmp_path)
    env=tmp_path/'ark.env';env.write_text('ARK_API_KEY=fixture-ark-secret-2\n')
    t=GatewayTransport(tmp_path/'r',route='ark',key_file=env,usage_root=old,local_usage=local,deadline=time.time()+60,slot_dir=tmp_path/'s')
    t.opener=_Opener(statuses=[429,429,200])
    body=dict(model=t.model,messages=[dict(role='user',content='fixture')],max_tokens=8192)
    assert [t(t.endpoint,body,10)[0] for _ in range(3)]==[429,429,200]
    responses=sorted((tmp_path/'r').glob('response*.json'))
    assert [json.loads(x.read_text())['rate_limit_streak'] for x in responses]==[1,2,0]
    (tmp_path/'s'/'limit.json').write_text(json.dumps(dict(max_inflight=16)))
    assert t(t.endpoint,body,10)[0]==200
    (tmp_path/'s'/'limit.json').write_text(json.dumps(dict(max_inflight=17)))
    t.opener=_Opener(statuses=[200])
    assert t(t.endpoint,body,10)[0]==200                       # clamped to the cap (16), never raised
    waits=[json.loads(x) for x in (tmp_path/'r'/'slot_wait.jsonl').read_text().splitlines()]
    assert waits[-1]['cap']==16 and waits[-1]['requested_limit_clamped']==17


def test_gateway_route_is_unchanged(tmp_path):
    old,local=_ledger_dir(tmp_path)
    key=tmp_path/'key';key.write_text('GATEWAY_API_KEY=fixture-private-key\n')
    t=GatewayTransport(tmp_path/'requests',key_file=key,usage_root=old,local_usage=local,deadline=time.time()+60,slot_dir=tmp_path/'slots')
    assert t.route=='gateway' and t.endpoint==ENDPOINT and t.model==MODEL
    assert json.loads((tmp_path/'slots'/'limit.json').read_text())['max_inflight']==1
    t.opener=_Opener(model='OFFLINE_FIXTURE')
    body=dict(model=MODEL,messages=[dict(role='user',content='fixture')],max_tokens=8192,reasoning_effort='high')
    assert t(ENDPOINT,body,10)[0]==200 and json.loads((old/'api_usage.json').read_text())['requests']==1
    assert not (old/'api_usage_ark.json').exists()


def test_rate_limited_and_refused_requests_bill_no_tokens_and_reserve_nothing(tmp_path):
    # 2026-11-08: 1163 Ark 429s had each reserved their accounting bound and exhausted the 1e9 input cap (batch-06 stall).
    key=tmp_path/'key';key.write_text('GATEWAY_API_KEY=fixture-private-key\n')
    old=tmp_path/'ledger';old.mkdir();local=tmp_path/'local.json'
    initial=dict(requests=0,development_requests=0,input_tokens=0,output_tokens=0,unknown_usage_requests=0,
                 unreported_input_reserve=0,unreported_output_reserve=0,pending_input=0,pending_output=0)
    (old/'api_usage.json').write_text(json.dumps(initial));local.write_text(json.dumps(dict(initial,pending={})))
    t=GatewayTransport(tmp_path/'requests',key_file=key,usage_root=old,local_usage=local,
                       deadline=time.time()+60,slot_dir=tmp_path/'slots')
    codes=[429,429,403,503]
    class Opener:
        def open(self,request,timeout):
            code=codes.pop(0)
            raise urllib.error.HTTPError(ENDPOINT,code,'x',{},BytesIO(b'{"error":{"code":"ModelAccountTpmRateLimitExceeded"}}'))
    t.opener=Opener()
    body=dict(model=MODEL,messages=[dict(role='user',content='fixture')],max_tokens=8192)
    assert [t(ENDPOINT,body,10)[0] for _ in range(4)]==[429,429,403,503]
    d=json.loads((old/'api_usage.json').read_text())
    assert d['requests']==4 and d['pending_input']==0 and d['pending_output']==0
    assert d['rate_limited_requests']==2                      # the two 429s
    assert d['unknown_usage_requests']==1                     # only the 503 (the provider may have processed it)
    assert d['unreported_input_reserve']>=128000 and d['unreported_input_reserve']<2*128000+1   # one bound, not four
    assert d['unreported_output_reserve']==8192


def test_gateway_route_reads_the_env_key_file_and_keeps_the_legacy_path_for_audit(tmp_path):
    # 2026-11-08 afternoon: the user replaced the exhausted gateway key; the route reads GATEWAY_API_KEY from an env file.
    from pyrualean_forecast.gateway import ROUTES, read_credential
    g = ROUTES['gateway']
    assert g['key_format'] == 'env' and g['key_var'] == 'GATEWAY_API_KEY' and g['key_file'].endswith('/gateway_deepseek_v2.env')
    assert g['legacy_key_file'].endswith('/pyrualean_acwm_20261102_v1/gateway.key') and ROUTES['ark']['key_var'] == 'ARK_API_KEY'
    f = tmp_path / 'g.env'; f.write_text('# comment\nGATEWAY_API_KEY="fixture-gw"\n')
    assert read_credential(f, 'env', g) == 'fixture-gw'
    f.write_text('GATEWAY_API_KEY=x\nGATEWAY_BASE_URL=http://elsewhere/v1\n')
    import pytest as _pytest
    with _pytest.raises(ValueError):
        read_credential(f, 'env', g)
    f.write_text('ARK_API_KEY=only-ark\n')
    with _pytest.raises(ValueError):
        read_credential(f, 'env', g)        # the gateway variable is required
