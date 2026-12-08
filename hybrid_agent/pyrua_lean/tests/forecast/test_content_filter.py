"""2026-11-09 user decision (relayed): gateway content-filter refusals (HTTP 400 DataInspectionFailed) are recovered inside the request:
identical resends, then the refused image replaced by a text note, then an engineering failure rerun under a new identity."""
import base64
from io import BytesIO
import json
import time
import urllib.error

from pyrualean_forecast import gateway
from pyrualean_forecast.gateway import GatewayTransport, ENDPOINT, MODEL, CONTENT_FILTER_TEXT

REFUSAL = (b'{"error":{"message":"{\\"error\\":{\\"message\\":\\"<400> InternalError.Algo.DataInspectionFailed: Input image data '
           b'may contain inappropriate content.\\",\\"type\\":\\"upstream_error\\",\\"code\\":4000008}}"}}')


def _transport(tmp_path):
    key = tmp_path / 'key'; key.write_text('GATEWAY_API_KEY=fixture-private-key\n')
    old = tmp_path / 'ledger'; old.mkdir(); local = tmp_path / 'local.json'
    initial = dict(requests=0, development_requests=0, input_tokens=0, output_tokens=0, unknown_usage_requests=0,
                   unreported_input_reserve=0, unreported_output_reserve=0, pending_input=0, pending_output=0)
    (old / 'api_usage.json').write_text(json.dumps(initial)); local.write_text(json.dumps(dict(initial, pending={})))
    episode = tmp_path / 'episode'; episode.mkdir()
    return GatewayTransport(episode / 'requests', key_file=key, usage_root=old, local_usage=local,
                            deadline=time.time() + 60, slot_dir=tmp_path / 'slots'), episode


def _image(n):
    return dict(type='image_url', image_url=dict(url='data:image/png;base64,' + base64.b64encode(b'fixture-image-%d' % n).decode()))


def _opener(plan, bodies):
    class Opener:
        def open(self, request, timeout):
            bodies.append(json.loads(request.data))
            if plan.pop(0) == 'refuse':
                raise urllib.error.HTTPError(ENDPOINT, 400, 'bad', {}, BytesIO(REFUSAL))
            response = BytesIO(json.dumps(dict(model='OFFLINE_FIXTURE', choices=[dict(message=dict(content='ok'))],
                                               usage=dict(prompt_tokens=10, completion_tokens=1))).encode())
            response.status = 200
            return response
    return Opener()


def _events(episode):
    return [json.loads(l) for l in (episode / 'openai_events.jsonl').read_text().splitlines() if l.strip()]


def test_identical_resends_recover_a_random_refusal(tmp_path):
    t, episode = _transport(tmp_path); bodies = []
    t.opener = _opener(['refuse'] * 3 + ['ok'], bodies)
    body = dict(model=MODEL, messages=[dict(role='user', content=[dict(type='text', text='look'), _image(1)])], max_tokens=8192)
    assert [t(ENDPOINT, body, 10)[0] for _ in range(4)] == [503, 503, 503, 200]
    assert all(b == bodies[0] for b in bodies)                        # (a) the request is resent unchanged
    assert [e['stage'] for e in _events(episode)] == ['resend', 'resend', 'resend', 'recovered']
    summary = json.loads((episode / 'provider_content_filter.json').read_text())
    assert summary['exhausted'] is False and len(summary['events']) == 4
    assert all('fixture-private-key' not in p.read_text() for p in (episode / 'requests').glob('*.json'))


def test_refused_image_is_replaced_by_text_in_this_and_later_requests(tmp_path):
    t, episode = _transport(tmp_path); bodies = []
    t.opener = _opener(['ok'] + ['refuse'] * 4 + ['ok', 'ok'], bodies)
    first = dict(model=MODEL, messages=[dict(role='user', content=[dict(type='text', text='start'), _image(1)])], max_tokens=8192)
    assert t(ENDPOINT, first, 10)[0] == 200                           # image 1 accepted
    msgs = first['messages'] + [dict(role='assistant', content='', tool_calls=[]), dict(role='user', content=[_image(1), _image(2)])]
    second = dict(first, messages=msgs)
    assert [t(ENDPOINT, second, 10)[0] for _ in range(5)] == [503, 503, 503, 503, 200]
    replaced = bodies[5]['messages'][-1]['content']
    assert replaced[0]['type'] == 'image_url' and replaced[1] == dict(type='text', text=CONTENT_FILTER_TEXT)   # only the new image
    third = dict(first, messages=msgs + [dict(role='user', content='next')])
    assert t(ENDPOINT, third, 10)[0] == 200
    assert bodies[6]['messages'][-2]['content'][1] == dict(type='text', text=CONTENT_FILTER_TEXT)          # stays replaced
    assert second['messages'][-1]['content'][1]['type'] == 'image_url'                                     # caller's transcript untouched
    stages = [e['stage'] for e in _events(episode)]
    assert stages == ['resend', 'resend', 'resend', 'image_substituted', 'recovered']
    assert json.loads((episode / 'provider_content_filter.json').read_text())['exhausted'] is False


def test_exhausted_recovery_returns_the_actual_400_and_marks_the_episode(tmp_path):
    t, episode = _transport(tmp_path); bodies = []
    t.opener = _opener(['refuse'] * 5, bodies)
    body = dict(model=MODEL, messages=[dict(role='user', content=[_image(3)])], max_tokens=8192)
    assert [t(ENDPOINT, body, 10)[0] for _ in range(5)] == [503, 503, 503, 503, 400]
    assert bodies[4]['messages'][0]['content'][0] == dict(type='text', text=CONTENT_FILTER_TEXT)
    summary = json.loads((episode / 'provider_content_filter.json').read_text())
    assert summary['exhausted'] is True and [e['stage'] for e in summary['events']][-1] == 'exhausted'
    usage = json.loads((tmp_path / 'ledger' / 'api_usage.json').read_text())
    assert usage['requests'] == 5 and usage['pending_input'] == 0 and usage['unknown_usage_requests'] == 0   # 400s bill nothing


def test_refusal_without_a_new_image_is_exhausted_after_the_resends(tmp_path):
    t, episode = _transport(tmp_path); bodies = []
    t.opener = _opener(['refuse'] * 4, bodies)
    body = dict(model=MODEL, messages=[dict(role='user', content='text only')], max_tokens=8192)
    assert [t(ENDPOINT, body, 10)[0] for _ in range(4)] == [503, 503, 503, 400]
    assert json.loads((episode / 'provider_content_filter.json').read_text())['exhausted'] is True


def test_pool_slot_reruns_an_exhausted_unit_once_under_a_new_identity(tmp_path):
    from pyrualean_forecast import pool_slot
    out = tmp_path / 'ep'; out.mkdir()
    unit = dict(identity='native_ds_x_001_case_C_01', condition='C')
    now = time.time(); end = now + 20000
    assert pool_slot.content_filter_retry(unit, dict(status='planner_error'), out, now, end) is None          # no summary
    (out / 'provider_content_filter.json').write_text(json.dumps(dict(exhausted=False, events=[])))
    assert pool_slot.content_filter_retry(unit, dict(status='planner_error'), out, now, end) is None          # recovered
    (out / 'provider_content_filter.json').write_text(json.dumps(dict(exhausted=True, events=[dict(stage='exhausted')])))
    assert pool_slot.content_filter_retry(unit, dict(status='completed'), out, now, end) is None
    retry = pool_slot.content_filter_retry(unit, dict(status='planner_error'), out, now, end)
    assert retry['identity'] == 'native_ds_x_001_case_C_01_cf2' and retry['content_filter_retry_of'] == unit['identity']
    assert pool_slot.content_filter_retry(retry, dict(status='planner_error'), out, now, end) is None        # once only
    assert pool_slot.content_filter_retry(unit, dict(status='planner_error'), out, now, now + 7000) is None   # no time left


def test_all_C_closed_counts_the_content_filter_rerun(tmp_path):
    from pyrualean_forecast.sim_pool import all_C_closed
    schedule = dict(units=[dict(identity='u1', condition='C'), dict(identity='u2', condition='B')])
    (tmp_path / 'u1.json').write_text(json.dumps(dict(strategy_complete=False)))
    assert not all_C_closed(schedule, tmp_path)
    (tmp_path / 'u1_cf2.json').write_text(json.dumps(dict(strategy_complete=True)))
    assert all_C_closed(schedule, tmp_path)
