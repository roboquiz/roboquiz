from concurrent.futures import ThreadPoolExecutor
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
import json
from pathlib import Path
from tempfile import TemporaryDirectory
import threading
import time
import unittest
import urllib.request
from unittest.mock import patch

from pyrualean_forecast.shared_model import serialized_handler
from pyrualean_forecast.resource_owner import pid1_safe_identity
from pyrualean_forecast.pool_slot import normal_result, source_provenance, drain_requested, boot_signature, boot_retry, BOOT_RETRY_COOLDOWN_S


class PoolRuntimeTests(unittest.TestCase):
    def test_default_owner_identity_call_is_preserved(self):
        marker=object()
        def original(pid=None):
            return marker if pid is None else {'pid':pid}
        with TemporaryDirectory() as root:
            wrapped=pid1_safe_identity(original,Path(root)/'excluded.jsonl')
            self.assertIs(wrapped(),marker)
            self.assertEqual(wrapped(8),{'pid':8})

    def test_policy_budget_and_malformed_replies_do_not_authorize_retries(self):
        self.assertTrue(normal_result({'status':'call_budget','environment_success':False}))
        self.assertTrue(normal_result({'status':'malformed','generation':{'errors':['tool arguments did not parse']}}))
        self.assertFalse(normal_result({'status':'boot_error'}))
        self.assertFalse(normal_result({'status':'planner_error'}))
        self.assertFalse(normal_result({}))

    def test_only_unreadable_non_descendant_pid1_is_excluded(self):
        def original(pid):
            if pid in (1, 42):
                raise PermissionError('unreadable')
            return {'pid':pid}
        with TemporaryDirectory() as root:
            wrapped=pid1_safe_identity(original,Path(root)/'excluded.jsonl')
            # The actual resource owner is a child of the OCI/Pod entry. A CPU
            # test runner itself can be PID1, which must not be excluded as self.
            with patch('pyrualean_forecast.resource_owner.os.getpid',return_value=9):
                self.assertIsNone(wrapped(1))
                self.assertEqual(wrapped(8),{'pid':8})
                with self.assertRaises(PermissionError):
                    wrapped(42)
            with patch('pyrualean_forecast.resource_owner.os.getpid',return_value=1):
                with self.assertRaises(PermissionError):
                    wrapped(1)
            value=json.loads((Path(root)/'excluded.jsonl').read_text())
            self.assertFalse(value['signal_allowed'])

    def test_health_stays_responsive_while_inference_is_serialized(self):
        entered=threading.Event();release=threading.Event()
        state={'active':0,'peak':0,'calls':0}
        class BackendHandler(BaseHTTPRequestHandler):
            def log_message(self,*_):pass
            def authenticated(self):return True
            def do_GET(self):
                self.send_response(200);self.end_headers();self.wfile.write(b'ready')
            def do_POST(self):
                state['active']+=1;state['peak']=max(state['peak'],state['active'])
                state['calls']+=1;entered.set();release.wait(3)
                self.send_response(200);self.end_headers();self.wfile.write(b'prediction')
                state['active']-=1
        with TemporaryDirectory() as root:
            server=ThreadingHTTPServer(('127.0.0.1',0),serialized_handler(
                BackendHandler,threading.Lock(),Path(root)/'queue.jsonl'))
            thread=threading.Thread(target=server.serve_forever);thread.start()
            url='http://127.0.0.1:'+str(server.server_port)
            try:
                with ThreadPoolExecutor(max_workers=2) as pool:
                    def predict():
                        with urllib.request.urlopen(urllib.request.Request(url,data=b'x'),timeout=4) as response:
                            return response.read()
                    first=pool.submit(predict)
                    self.assertTrue(entered.wait(2))
                    second=pool.submit(predict)
                    with urllib.request.urlopen(url,timeout=1) as response:
                        self.assertEqual(response.read(),b'ready')
                    self.assertFalse(first.done())
                    release.set()
                    self.assertEqual(first.result(),b'prediction')
                    self.assertEqual(second.result(),b'prediction')
                self.assertEqual(state['peak'],1)
                self.assertEqual(state['calls'],2)
            finally:
                release.set();server.shutdown();thread.join();server.server_close()


if __name__=='__main__':unittest.main()


def test_receipt_provenance_names_the_export_and_its_commit(tmp_path):
    import subprocess
    run = lambda *a: subprocess.check_output(['git', '-C', str(tmp_path), *a], text=True).strip()
    run('init', '-q'); (tmp_path / 'f.txt').write_text('x')
    run('add', 'f.txt'); run('-c', 'user.name=fixture', '-c', 'user.email=fixture@example.invalid', 'commit', '-q', '-m', 'fixture')
    value = source_provenance(tmp_path)
    assert value == dict(source_export=str(tmp_path), source_commit=run('rev-parse', 'HEAD'))
    assert len(value['source_commit']) == 40


def test_operator_drain_file_stops_new_claims_only(tmp_path):
    assert not drain_requested(tmp_path)
    (tmp_path / 'drain.json').write_text('{}')
    assert drain_requested(tmp_path)


def test_boot_error_signature_names_the_start_up_race_and_keeps_the_error_lines(tmp_path):
    client = tmp_path / 'robodojo_eval_client.log'
    client.write_text('[INFO] Resetting\n2026-11-08T05:00:01Z [Error] [rtx.optixdenoising.plugin] OptiX denoiser init failed: '
                      'cudaErrorStreamCaptureUnsupported (operation not permitted when stream is capturing)\n[Warning] harmless\n')
    pour = tmp_path / 'pour.log'
    pour.write_text('ValueError: single canonical cloud unstable after commit\n')
    sig = boot_signature(client, tmp_path / 'absent.log', pour)
    assert sig['signatures'] == ['cuda_graph_capture_vs_optix_denoiser', 'pour_canonical_cloud_unstable_after_commit']
    assert any('cudaErrorStreamCaptureUnsupported' in line for line in sig['last_error_lines']) and not any('harmless' in l for l in sig['last_error_lines'])


def test_boot_error_gets_one_retry_under_a_new_identity_only(tmp_path):
    unit = dict(identity='native_ds_v14_4b06B_006_find_category_outlier_ID1_B_01', condition='B', case_spec='x')
    retry = boot_retry(unit, dict(status='boot_error'), now=1000.0, end=1000.0 + BOOT_RETRY_COOLDOWN_S + 7531)
    assert retry['identity'] == unit['identity'] + '_a2' and retry['boot_attempt'] == 2 and retry['boot_retry_of'] == unit['identity']
    assert retry['logical_id'] == unit['identity'] and retry['case_spec'] == 'x'
    assert boot_retry(retry, dict(status='boot_error'), 1000.0, 1e12) is None                    # second failure -> hold
    assert boot_retry(unit, dict(status='planner_error'), 1000.0, 1e12) is None                  # not a start-up failure
    assert boot_retry(unit, dict(status='boot_error'), 1000.0, 1000.0 + 7000) is None            # no time for a complete episode


def test_central_counts_a_unit_closed_by_its_boot_retry(tmp_path):
    from pyrualean_forecast.sim_pool import all_C_closed
    schedule = dict(units=[dict(identity='u1', condition='C'), dict(identity='u2', condition='C'), dict(identity='b', condition='B')])
    (tmp_path / 'u1.json').write_text(json.dumps(dict(strategy_complete=True)))
    (tmp_path / 'u2.json').write_text(json.dumps(dict(strategy_complete=False, status='boot_error')))
    assert not all_C_closed(schedule, tmp_path)
    (tmp_path / 'u2_a2.json').write_text(json.dumps(dict(strategy_complete=True)))
    assert all_C_closed(schedule, tmp_path)
