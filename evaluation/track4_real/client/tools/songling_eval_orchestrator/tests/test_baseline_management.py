import copy
import io
import json
from pathlib import Path
import subprocess
import sys
import tarfile
import tempfile
import threading
import unittest
from unittest.mock import Mock, patch

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from core import ConfigStore, EvalError, EvalOrchestrator, TaskCatalog, LayoutCatalog, RosBridge
from model_catalog import catalog_snapshot, resolve_selection, selection_patch


class Process:
    def __init__(self, running=False):
        self.running = running
        self.stops = 0
    def status(self):
        return {'running': self.running, 'owned': self.running}
    def stop(self):
        self.running = False
        self.stops += 1
        return self.status()


class BaselineSelectionTests(unittest.TestCase):
    def setUp(self):
        self.temp = tempfile.TemporaryDirectory()
        root = Path(self.temp.name)
        self.store = ConfigStore(root/'config.json')
        self.store.save({'paths': {'recordings': str(root/'recordings')},
                         'a800': {'sshTarget':'root@server','checkpoint':'/old/weights','remoteRepo':'/old/runtime'},
                         'client': {'arguments':['--execute-actions'],
                                    'taskProfiles':{'T2':{'episodeHorizon':'1500','maxEpisodeSteps':'1500'}},
                                    'profile':{'episodeHorizon':'1500','maxEpisodeSteps':'1500'}}})
        self.o = EvalOrchestrator(self.store, TaskCatalog(), LayoutCatalog(root/'layouts'), RosBridge(self.store.get()))
        self.o.a800 = Process(True)
        self.o.client = Process()
        self.o.dcs = Mock()
        self.o.dcs.status.return_value = {'is_collecting':False,'is_converting':False,'mcap_queue':{}}
        self.o.policy_health = lambda reset=False: {'active':False,'error':'not connected'}
        self.o._policy_health_raw = lambda reset=False, url=None: {'active':False,'error':'not connected'}
        self.manager = self.o.baselines
        self.manager.preflight = Mock(return_value={'success':True})
        self.manager.stage_runtime = Mock(return_value={'directory':'/managed/runtime'})
        self.manager.remote_resident_health = Mock(return_value={'active': False})
        def start():
            self.o.a800.running = True
            self.o.a800_launch_settings = self.o._a800_identity(self.store.get()['a800'])
            return {'process':self.o.a800.status(),'health':{'active':False}}
        self.o.start_a800 = Mock(side_effect=start)
        self.catalog = catalog_snapshot()

    def tearDown(self):
        self.temp.cleanup()

    def choice(self, model_id):
        m = next(m for m in self.catalog['models'] if m['id']==model_id)
        return model_id, m['checkpoints'][0]['id']

    def managed(self, name):
        s = resolve_selection(self.catalog, *self.choice(name))
        self.store.save(selection_patch(self.store.get(), s))
        return s

    def test_all_choices_apply_joint_and_eef_atomically_preserving_horizon(self):
        for name in ['hyvla','pi05','fastwam','openwam','xvla','lingbot_vla','scale2act']:
            result = self.manager.select(*self.choice(name))
            c=result['config'];p=c['client']['profile'];args=c['client']['arguments']
            self.assertEqual(c['a800']['modelId'], name)
            self.assertEqual(args[args.index('--action-interface')+1],p['actionInterface'])
            self.assertEqual('--eef-command-mode' in args,p['actionInterface']=='eef')
            self.assertEqual(c['client']['taskProfiles']['T2']['episodeHorizon'],'1500')
            self.assertIn('--execute-actions',args)
            self.manager.validate_configuration(c)

    def test_preflight_failure_preserves_working_server_and_exact_config(self):
        before=self.store.path.read_bytes()
        self.manager.preflight.side_effect=EvalError('SSH unavailable',502)
        with self.assertRaises(EvalError):self.manager.select(*self.choice('fastwam'))
        self.assertEqual(self.store.path.read_bytes(),before)
        self.assertTrue(self.o.a800.running)
        self.assertEqual(self.o.a800.stops,0)
        self.manager.stage_runtime.assert_not_called()

    def test_staging_failure_preserves_working_server(self):
        before=self.store.get();self.manager.stage_runtime.side_effect=EvalError('copy failed')
        with self.assertRaises(EvalError):self.manager.select(*self.choice('hyvla'))
        self.assertEqual(self.store.get(),before);self.assertEqual(self.o.a800.stops,0)

    def test_failed_local_launch_restores_previous_complete_config(self):
        before=self.store.get();self.o.start_a800.side_effect=RuntimeError('spawn failed')
        with self.assertRaisesRegex(RuntimeError,'spawn failed'):self.manager.select(*self.choice('pi05'))
        self.assertEqual(self.store.get(),before)
        self.assertNotIn('modelId',self.store.get()['a800'])

    def test_active_rollout_client_home_recording_and_conversion_block_switch(self):
        checks=[('current',{'status':'stopped'}),('client',True),('home',True),('recording',True),('conversion',True)]
        for kind,value in checks:
            with self.subTest(kind=kind):
                self.o.current=None;self.o.client.running=False
                self.o.dcs.status.return_value={'is_collecting':False,'mcap_queue':{}}
                if kind=='current':self.o.current=value
                if kind=='client':self.o.client.running=True
                if kind=='home':self.o.motion_lock.acquire()
                if kind=='recording':self.o.dcs.status.return_value['is_collecting']=True
                if kind=='conversion':self.o.dcs.status.return_value['mcap_queue']={'queue_size':1}
                try:
                    with self.assertRaises(EvalError):self.manager.select(*self.choice('xvla'))
                finally:
                    if kind=='home':self.o.motion_lock.release()
        self.manager.preflight.assert_not_called();self.assertEqual(self.o.a800.stops,0)
        self.manager.remote_resident_health.assert_not_called()

    def test_external_server_not_stopped(self):
        self.o.a800.running=False;self.o._policy_health_raw=lambda reset=False,url=None:{'active':True}
        with self.assertRaisesRegex(EvalError,'外部'):self.manager.select(*self.choice('pi05'))
        self.assertEqual(self.o.a800.stops,0)

    def test_confirmed_matching_external_service_attaches_without_deploy_or_stop(self):
        selection=self.managed('pi05');settings=self.store.save({'a800':{'allowExternalServer':True}})['a800']
        self.o.a800.running=False
        health={'active':True,'response':{'model_name':'pi05','checkpoint':settings['checkpoint'],
            'representation':'joint','action_dim':14,'action_chunk_protocol':'joint14_chunk_v1','action_dt':.1}}
        self.o._policy_health_raw=lambda reset=False,url=None:health
        self.o.start_a800.side_effect=None
        self.o.start_a800.return_value={'attached':True,'process':{'running':False},'health':health}
        result=self.manager.select(*self.choice('pi05'))
        self.assertTrue(result['attached']);self.assertTrue(self.o.external_server)
        self.assertEqual(self.o.a800.stops,0)
        self.manager.preflight.assert_not_called();self.manager.stage_runtime.assert_not_called()

    def test_resident_pair_reselection_preserves_existing_attach_permission(self):
        self.managed('fastwam')
        self.store.save({'a800': {'allowExternalServer': True}})
        replies = {}
        for name in ('fastwam', 'pi05'):
            selection = resolve_selection(self.catalog, *self.choice(name))
            settings = selection_patch(self.store.get(), selection)['a800']
            replies[f"ws://127.0.0.1:{settings['localPort']}"] = {
                'active': True, 'response': {
                    'model_name': name, 'checkpoint': settings['checkpoint'],
                    'representation': 'joint', 'action_dim': 14,
                    'action_chunk_protocol': 'joint14_chunk_v1', 'action_dt': .1}}
        self.o._policy_health_raw = lambda reset=False, url=None: replies[url or self.o.policy_url()]

        # Reapplying the owned model used to clear permission, so the next
        # switch to the already-running paired model failed before attachment.
        result = self.manager.select(*self.choice('fastwam'))
        self.assertTrue(result['config']['a800']['allowExternalServer'])
        self.manager.preflight.reset_mock()
        self.manager.stage_runtime.reset_mock()
        for name in ('pi05', 'fastwam'):
            with self.subTest(name=name):
                result = self.manager.select(*self.choice(name))
                self.assertEqual(result['config']['a800']['modelId'], name)
                self.assertTrue(result['config']['a800']['allowExternalServer'])
                self.assertTrue(self.o.external_server)
                self.assertTrue(result['preflight']['connectedServiceIdentityVerified'])
        self.manager.preflight.assert_not_called()
        self.manager.stage_runtime.assert_not_called()

    def test_matching_resident_target_still_requires_existing_attach_permission(self):
        self.managed('fastwam')
        self.store.save({'a800': {'allowExternalServer': False}})
        selection = resolve_selection(self.catalog, *self.choice('pi05'))
        health = {'active': True, 'response': {
            'model_name': 'pi05', 'checkpoint': selection['checkpoint']['path'],
            'representation': 'joint', 'action_dim': 14,
            'action_chunk_protocol': 'joint14_chunk_v1', 'action_dt': .1}}
        self.o._policy_health_raw = lambda reset=False, url=None: health
        before = self.store.get()
        with self.assertRaisesRegex(EvalError, '外部策略服务'):
            self.manager.select(*self.choice('pi05'))
        self.assertEqual(self.store.get(), before)
        self.assertFalse(self.store.get()['a800']['allowExternalServer'])
        self.assertEqual(self.o.a800.stops, 0)
        self.manager.preflight.assert_not_called()
        self.manager.stage_runtime.assert_not_called()

    def test_external_checkpoint_mismatch_rejected_even_when_attach_enabled(self):
        self.managed('pi05');self.store.save({'a800':{'allowExternalServer':True}})
        before=self.store.get();self.o.a800.running=False
        self.o._policy_health_raw=lambda reset=False,url=None:{'active':True,'response':{'model_name':'pi05','checkpoint':'/wrong'}}
        with self.assertRaisesRegex(EvalError,'Checkpoint'):self.manager.select(*self.choice('pi05'))
        self.assertEqual(self.store.get(),before);self.assertEqual(self.o.a800.stops,0)

    def resident_health(self, name='fastwam'):
        selection = resolve_selection(self.catalog, *self.choice(name))
        return {'active': True, 'response': {
            'type': 'pong', 'model_name': name, 'checkpoint': selection['checkpoint']['path'],
            'representation': 'joint', 'action_dim': 14,
            'action_chunk_protocol': 'joint14_chunk_v1', 'action_dt': .1}}

    def test_authorized_remote_resident_with_missing_disk_weight_only_reconnects(self):
        self.managed('pi05')
        self.store.save({'a800': {'allowExternalServer': True}})
        health = self.resident_health()
        self.manager.remote_resident_health.return_value = health
        # A newly created forward must not require the pruned checkpoint or
        # stage/deploy another model alongside the resident.
        self.manager.preflight.side_effect = AssertionError('disk checkpoint was pruned')
        def reconnect(settings):
            self.assertEqual(settings['modelId'], 'fastwam')
            self.o.a800.running = True
            self.o.external_server = False
            self.o._a800_tunnel_only = True
            return health
        self.o._recover_a800_tunnel = Mock(side_effect=reconnect)
        result = self.manager.select(*self.choice('fastwam'))
        self.assertEqual(result['config']['a800']['modelId'], 'fastwam')
        self.assertTrue(result['connectedResidentService'])
        self.assertTrue(result['preflight']['connectedServiceIdentityVerified'])
        self.assertFalse(result['preflight']['diskAssetsRevalidated'])
        self.assertFalse(result['preflight']['restartabilityVerified'])
        self.o._recover_a800_tunnel.assert_called_once()
        self.o.start_a800.assert_not_called()
        self.manager.preflight.assert_not_called()
        self.manager.stage_runtime.assert_not_called()

    def mark_fastwam_disk_missing(self):
        self.manager.cache = copy.deepcopy(self.catalog)
        model = next(m for m in self.manager.cache['models'] if m['id'] == 'fastwam')
        model['checkpoints'][0]['available'] = False

    def current_fastwam_tunnel(self):
        self.managed('fastwam')
        self.store.save({'a800': {'allowExternalServer': True}})
        self.o._a800_tunnel_only = True
        self.o.a800_launch_settings = self.o._a800_identity(self.store.get()['a800'])
        health = self.resident_health('fastwam')
        self.o._policy_health_raw = lambda reset=False, url=None: health
        return health

    def test_current_resident_reselection_keeps_tunnel_with_pruned_checkpoint(self):
        self.current_fastwam_tunnel()
        self.mark_fastwam_disk_missing()
        before = self.store.path.read_bytes()
        self.manager.preflight.side_effect = AssertionError('disk checkpoint was pruned')
        self.o._recover_a800_tunnel = Mock()
        result = self.manager.select(*self.choice('fastwam'))
        self.assertTrue(result['reusedConnection'])
        self.assertTrue(result['connectedResidentService'])
        self.assertTrue(result['preflight']['connectedServiceIdentityVerified'])
        self.assertFalse(result['preflight']['diskAssetsRevalidated'])
        self.assertFalse(result['preflight']['restartabilityVerified'])
        self.assertEqual(self.store.path.read_bytes(), before)
        self.assertEqual(self.o.a800.stops, 0)
        self.assertTrue(self.o._a800_tunnel_only)
        self.o.start_a800.assert_not_called()
        self.o._recover_a800_tunnel.assert_not_called()
        self.manager.preflight.assert_not_called()
        self.manager.stage_runtime.assert_not_called()
        self.manager.remote_resident_health.assert_not_called()
        snap = self.manager.snapshot()
        fastwam = next(m for m in snap['models'] if m['id'] == 'fastwam')
        self.assertFalse(fastwam['checkpoints'][0]['available'])

    def test_current_resident_reselection_still_verifies_identity_and_protocol(self):
        health = self.current_fastwam_tunnel()
        self.mark_fastwam_disk_missing()
        good = copy.deepcopy(health['response'])
        before = self.store.path.read_bytes()
        for key, value in [('model_name', 'pi05'), ('checkpoint', '/wrong'),
                           ('representation', 'eef'), ('action_dim', 20),
                           ('action_chunk_protocol', 'legacy'), ('action_dt', .2)]:
            with self.subTest(key=key):
                health['response'] = {**good, key: value}
                with self.assertRaises(EvalError):
                    self.manager.select(*self.choice('fastwam'))
                self.assertEqual(self.store.path.read_bytes(), before)
                self.assertEqual(self.o.a800.stops, 0)
        self.o.start_a800.assert_not_called()
        self.manager.preflight.assert_not_called()

    def test_unhealthy_current_resident_still_checks_missing_disk_before_deploy(self):
        self.current_fastwam_tunnel()
        self.mark_fastwam_disk_missing()
        self.o._policy_health_raw = lambda reset=False, url=None: {'active': False}
        self.manager.preflight.side_effect = EvalError('checkpoint missing/incomplete', 502)
        before = self.store.path.read_bytes()
        with self.assertRaisesRegex(EvalError, 'checkpoint missing/incomplete'):
            self.manager.select(*self.choice('fastwam'))
        self.manager.remote_resident_health.assert_called_once()
        self.manager.preflight.assert_called_once()
        self.assertEqual(self.store.path.read_bytes(), before)
        self.assertEqual(self.o.a800.stops, 0)
        self.manager.stage_runtime.assert_not_called()
        self.o.start_a800.assert_not_called()

    def test_refreshed_missing_disk_does_not_block_verified_remote_resident(self):
        self.managed('pi05')
        self.store.save({'a800': {'allowExternalServer': True}})
        self.mark_fastwam_disk_missing()
        health = self.resident_health('fastwam')
        self.manager.remote_resident_health.return_value = health
        self.o._recover_a800_tunnel = Mock(return_value=health)
        self.manager.preflight.side_effect = AssertionError('disk checkpoint was pruned')
        result = self.manager.select(*self.choice('fastwam'))
        self.assertTrue(result['connectedResidentService'])
        self.manager.validate_configuration(self.store.get())
        self.manager.validate_health(self.store.get()['a800'], health)
        self.manager.preflight.assert_not_called()

    def test_owned_model_deployment_reselection_still_requires_asset_preflight(self):
        self.current_fastwam_tunnel()
        self.o._a800_tunnel_only = False
        self.mark_fastwam_disk_missing()
        self.manager.preflight.side_effect = EvalError('checkpoint missing/incomplete', 502)
        with self.assertRaisesRegex(EvalError, 'checkpoint missing/incomplete'):
            self.manager.select(*self.choice('fastwam'))
        self.manager.preflight.assert_called_once()
        self.assertEqual(self.o.a800.stops, 0)

    def test_loaded_resident_identity_survives_catalog_disk_pruning(self):
        health = self.current_fastwam_tunnel()
        self.mark_fastwam_disk_missing()
        self.o.policy_health = Mock(return_value=health)
        loaded = self.o.loaded_model()
        self.assertEqual(loaded['modelId'], 'fastwam')
        self.assertTrue(loaded['checkpointIdentityVerified'])
        self.assertEqual(loaded['source'], 'server')
        self.assertNotIn('identityError', loaded)

    def test_remote_probe_requires_prior_external_attach_permission(self):
        self.managed('pi05')
        self.store.save({'a800': {'allowExternalServer': False}})
        self.manager.remote_resident_health.return_value = self.resident_health()
        self.manager.select(*self.choice('fastwam'))
        self.manager.remote_resident_health.assert_not_called()
        self.manager.preflight.assert_called_once()
        self.assertFalse(self.store.get()['a800']['allowExternalServer'])

    def test_offline_remote_resident_uses_original_asset_preflight(self):
        self.managed('pi05')
        self.store.save({'a800': {'allowExternalServer': True}})
        self.manager.remote_resident_health.return_value = {'active': False, 'error': 'connection refused'}
        self.manager.select(*self.choice('fastwam'))
        self.manager.remote_resident_health.assert_called_once()
        self.manager.preflight.assert_called_once()
        self.manager.stage_runtime.assert_called_once()
        self.o.start_a800.assert_called_once()

    def test_remote_identity_mismatch_preserves_working_model_and_config(self):
        self.managed('pi05')
        self.store.save({'a800': {'allowExternalServer': True}})
        before = self.store.path.read_bytes()
        for key, value in [('model_name', 'pi05'), ('checkpoint', '/wrong'),
                           ('representation', 'eef'), ('action_dim', 20),
                           ('action_chunk_protocol', 'legacy'), ('action_dt', .2)]:
            with self.subTest(key=key):
                health = self.resident_health()
                health['response'][key] = value
                self.manager.remote_resident_health.return_value = health
                with self.assertRaises(EvalError):
                    self.manager.select(*self.choice('fastwam'))
                self.assertEqual(self.store.path.read_bytes(), before)
                self.assertEqual(self.o.a800.stops, 0)
        self.manager.preflight.assert_not_called()
        self.manager.stage_runtime.assert_not_called()
        self.o.start_a800.assert_not_called()

    def test_disappearing_remote_resident_rolls_back_without_deploying_target(self):
        self.managed('pi05')
        self.store.save({'a800': {'allowExternalServer': True}})
        before = self.store.get()
        self.manager.remote_resident_health.return_value = self.resident_health()
        self.o._recover_a800_tunnel = Mock(return_value=None)
        restored_models = []
        self.o.start_a800.side_effect = lambda: restored_models.append(self.store.get()['a800']['modelId'])
        with self.assertRaises(EvalError) as caught:
            self.manager.select(*self.choice('fastwam'))
        self.assertEqual(caught.exception.code, 'resident_policy_connection_failed')
        self.assertEqual(self.store.get(), before)
        self.assertEqual(restored_models, ['pi05'])
        self.manager.preflight.assert_not_called()
        self.manager.stage_runtime.assert_not_called()

    def assert_switch_excludes_background_recovery(self, window):
        self.managed('fastwam')
        self.store.save({'a800': {'allowExternalServer': True}})
        old_settings = self.store.get()['a800']
        self.o.a800_launch_settings = self.o._a800_identity(old_settings)
        self.manager.remote_resident_health.return_value = self.resident_health('pi05')
        starts, background = [], []

        def tunnel(settings):
            starts.append(settings['modelId'])
            self.o.a800.running = True
            self.o.a800_launch_settings = self.o._a800_identity(settings)

        def health(reset=False, url=None):
            launch = self.o.a800_launch_settings or {}
            expected_url = f"ws://127.0.0.1:{launch.get('localPort')}"
            if self.o.a800.running and (url or self.o.policy_url()) == expected_url:
                return self.resident_health(launch['modelId'])
            return {'active': False}

        def poll(settings):
            worker = threading.Thread(target=lambda: background.append(
                self.o._recover_a800_tunnel(settings)))
            worker.start()
            worker.join(timeout=2)
            self.assertFalse(worker.is_alive(), 'health polling must not block a switch')

        self.o._start_a800_tunnel_only = Mock(side_effect=tunnel)
        self.o._policy_health_raw = health
        if window == 'old_stopped':
            original_stop = self.o.a800.stop
            def stop():
                result = original_stop()
                poll(old_settings)
                return result
            self.o.a800.stop = stop
        else:
            original_save = self.store.save
            def save(update):
                result = original_save(update)
                poll(result['a800'])
                return result
            self.store.save = save

        result = self.manager.select(*self.choice('pi05'))
        self.assertEqual(background, [None])
        self.assertEqual(starts, ['pi05'])
        self.assertEqual(result['config']['a800']['modelId'], 'pi05')
        self.assertTrue(result['health']['active'])
        self.o.start_a800.assert_not_called()
        self.manager.preflight.assert_not_called()
        self.manager.stage_runtime.assert_not_called()

    def test_poll_cannot_resurrect_old_forward_between_stop_and_config_save(self):
        self.assert_switch_excludes_background_recovery('old_stopped')

    def test_poll_cannot_take_over_new_forward_before_explicit_attachment(self):
        self.assert_switch_excludes_background_recovery('new_saved')

    def test_recovery_rejects_stale_settings_after_selection_changes(self):
        self.managed('fastwam')
        stale = self.store.get()['a800']
        self.managed('pi05')
        self.o.a800.running = False
        self.o._start_a800_tunnel_only = Mock()
        self.assertIsNone(self.o._recover_a800_tunnel(stale))
        self.o._start_a800_tunnel_only.assert_not_called()
        self.assertEqual(self.o.a800.stops, 0)

    def test_recovery_pings_explicit_target_and_rechecks_local_identity(self):
        self.managed('pi05')
        settings = self.store.get()['a800']
        self.o.a800.running = False
        self.o._start_a800_tunnel_only = Mock()
        self.o.policy_url = Mock(return_value='ws://127.0.0.1:18851')
        self.o._policy_health_raw = Mock(return_value=self.resident_health('pi05'))
        result = self.o._recover_a800_tunnel(settings)
        self.assertTrue(result['active'])
        self.o._policy_health_raw.assert_called_once_with(url='ws://127.0.0.1:18849')
        self.o.policy_url.assert_not_called()

        self.o._policy_health_raw.return_value = self.resident_health('fastwam')
        self.assertIsNone(self.o._recover_a800_tunnel(settings))
        self.assertEqual(self.o.a800.stops, 1)

    def test_resident_identity_change_after_remote_probe_rolls_back_without_deploy(self):
        self.managed('fastwam')
        self.store.save({'a800': {'allowExternalServer': True}})
        before = self.store.get()
        self.manager.remote_resident_health.return_value = self.resident_health('pi05')
        connected = []
        def tunnel(settings):
            connected.append(settings['modelId'])
            self.o.a800.running = True
        self.o._start_a800_tunnel_only = Mock(side_effect=tunnel)
        self.o._policy_health_raw = lambda reset=False, url=None: (
            self.resident_health('fastwam') if connected else {'active': False})
        restored = []
        self.o.start_a800.side_effect = lambda: restored.append(self.store.get()['a800']['modelId'])
        with self.assertRaises(EvalError) as caught:
            self.manager.select(*self.choice('pi05'))
        self.assertEqual(caught.exception.code, 'resident_policy_connection_failed')
        self.assertEqual(self.store.get(), before)
        self.assertEqual(connected, ['pi05'])
        self.assertEqual(restored, ['fastwam'])
        self.manager.preflight.assert_not_called()
        self.manager.stage_runtime.assert_not_called()

    def test_remote_probe_is_bounded_ping_only_and_rejects_non_pong(self):
        from baseline_management import BaselineManager
        self.managed('fastwam')
        settings = self.store.get()['a800']
        health = self.resident_health()
        with patch('baseline_management.subprocess.run', return_value=
                   subprocess.CompletedProcess([], 0, json.dumps(health), '')) as run:
            result = BaselineManager.remote_resident_health(self.manager, settings)
        self.assertEqual(result, health)
        command = run.call_args.args[0]
        self.assertEqual(command[-2:], ['root@server', 'python3 -'])
        self.assertNotIn('-L', command)
        script = run.call_args.kwargs['input']
        self.assertIn('ws://127.0.0.1:8851', script)
        self.assertIn('{"type":"ping"}', script)
        self.assertNotIn('deploy', script)
        self.assertNotIn('reset', script)
        self.assertEqual(run.call_args.kwargs['timeout'], 20)
        for response in ({'type': 'reset_ack'}, {'type': 'error'}, []):
            with self.subTest(response=response), patch('baseline_management.subprocess.run', return_value=
                    subprocess.CompletedProcess([], 0, json.dumps({'active': True, 'response': response}), '')):
                with self.assertRaises(EvalError):
                    BaselineManager.remote_resident_health(self.manager, settings)
        with patch('baseline_management.subprocess.run', return_value=
                   subprocess.CompletedProcess([], 0, json.dumps({
                       'active': False, 'connected': True, 'error': 'invalid JSON'}), '')):
            with self.assertRaises(EvalError):
                BaselineManager.remote_resident_health(self.manager, settings)

    def test_remote_probe_connection_failure_is_unavailable(self):
        from baseline_management import BaselineManager
        self.managed('fastwam')
        settings = self.store.get()['a800']
        with patch('baseline_management.subprocess.run', side_effect=subprocess.TimeoutExpired('ssh', 20)):
            self.assertFalse(BaselineManager.remote_resident_health(self.manager, settings)['active'])
        with patch('baseline_management.subprocess.run', return_value=
                   subprocess.CompletedProcess([], 255, '', 'connection refused')):
            self.assertFalse(BaselineManager.remote_resident_health(self.manager, settings)['active'])

    def test_invalid_checkpoint_cannot_be_injected(self):
        for key in ['/tmp/weights','; touch /tmp/nope',None,[],{'path':'/tmp/model'}]:
            with self.assertRaises(EvalError):self.manager.select('pi05',key)
        self.manager.preflight.assert_not_called()

    def test_managed_config_rejects_partial_interface_and_checkpoint_edits(self):
        self.managed('pi05')
        for update in [{'a800':{'checkpoint':'/other'}}, {'a800':{'modelId':'xvla'}},
                       {'client':{'arguments':['--action-interface','eef']}},
                       {'client':{'profile':{'actionInterface':'eef'}}}]:
            with self.assertRaises(EvalError):self.manager.validate_update(update)
        self.manager.validate_update({'client':{'profile':{'episodeHorizon':'100'}}})
        self.manager.validate_update({'a800':{'sshPort':4070}})

    def test_tampered_saved_arguments_are_blocked_before_execution(self):
        self.managed('xvla');c=self.store.get();i=c['client']['arguments'].index('--action-interface')
        c['client']['arguments'][i+1]='joint'
        with self.assertRaises(EvalError):self.manager.validate_configuration(c)

    def test_health_requires_exact_model_checkpoint_representation_and_timing(self):
        self.managed('xvla');settings=self.store.get()['a800']
        response={'model_name':'xvla','checkpoint':settings['checkpoint'],'representation':'eef',
                  'action_dim':20,'action_chunk_protocol':'eef20_chunk_v1','action_dt':4/30}
        self.manager.validate_health(settings,{'active':True,'response':response})
        for field,value in [('model_name','openwam'),('checkpoint','/wrong'),('representation','joint'),
                            ('action_dim',14),('action_chunk_protocol','legacy'),('action_dt',.1)]:
            with self.subTest(field=field),self.assertRaises(EvalError):
                self.manager.validate_health(settings,{'active':True,'response':{**response,field:value}})

    def test_loading_process_is_not_claimed_as_verified_checkpoint(self):
        self.managed('xvla');self.o.a800_launch_settings=self.o._a800_identity(self.store.get()['a800'])
        result=self.o.loaded_model();self.assertFalse(result['checkpointIdentityVerified'])

    def test_scale2act_accepts_openwam_server_only_with_exact_checkpoint_and_contract(self):
        self.managed('scale2act');settings=self.store.get()['a800']
        response={'model_name':'openwam','checkpoint':settings['checkpoint'],'representation':'eef',
                  'action_dim':20,'action_chunk_protocol':'eef20_chunk_v1','action_dt':.1}
        self.manager.validate_health(settings,{'active':True,'response':response})
        old_openwam=resolve_selection(self.catalog,*self.choice('openwam'))['checkpoint']['path']
        for field,value in [('model_name','xvla'),('checkpoint',old_openwam),('representation','joint'),
                            ('action_dim',14),('action_chunk_protocol','legacy'),('action_dt',1/30)]:
            with self.subTest(field=field),self.assertRaises(EvalError):
                self.manager.validate_health(settings,{'active':True,'response':{**response,field:value}})
        self.o._policy_health_raw=lambda reset=False,url=None:{'active':True,'response':response}
        self.o.policy_health=lambda reset=False:{'active':True,'response':response}
        self.o.a800_launch_settings=self.o._a800_identity(settings)
        loaded=self.o.loaded_model()
        self.assertEqual(loaded['name'],'Scale2Act')
        self.assertEqual(loaded['modelId'],'scale2act')
        self.assertEqual(loaded['checkpoint'],settings['checkpoint'])
        self.assertTrue(loaded['checkpointIdentityVerified'])

    def test_reset_ack_without_metadata_remains_valid(self):
        self.managed('pi05')
        with patch.object(self.o,'_policy_health_raw',return_value={'active':True,'operation':'reset','response':{'type':'reset_ack','episodeId':2}}):
            result=EvalOrchestrator.policy_health(self.o,True)
        self.assertTrue(result['active'])

    def test_runtime_upload_contains_only_reviewed_launchers_and_code(self):
        from baseline_management import BaselineManager
        sent=[]
        def run(command,**kwargs):
            sent.append((command,kwargs));return subprocess.CompletedProcess(command,0,b'BASELINE_RUNTIME_READY',b'')
        with patch('baseline_management.subprocess.run',side_effect=run):
            BaselineManager.stage_runtime(self.manager,self.store.get()['a800'])
        with tarfile.open(fileobj=io.BytesIO(sent[0][1]['input']),mode='r:gz') as archive:
            names=archive.getnames()
        self.assertIn('xvla/scripts/deploy.sh',names)
        self.assertIn('scale2act/scripts/deploy.sh',names)
        self.assertIn('runtime/tools/songling_eval_orchestrator/baseline_launch.py',names)
        self.assertIn('runtime/tools/hyvla_eval_server/server.py',names)
        self.assertFalse(any('id_rsa' in x or 'checkpoint' in x or '__pycache__' in x for x in names))

    def test_catalog_api_get_is_read_only_and_mutations_need_action_token(self):
        from app import create_app
        app=create_app(self.store.path);app.testing=True;client=app.test_client()
        with patch('baseline_management.subprocess.run',side_effect=AssertionError('GET must not SSH')):
            response=client.get('/api/models')
        self.assertEqual(response.status_code,200)
        self.assertEqual({m['id'] for m in response.get_json()['models']},
                         {'hyvla', 'pi05', 'fastwam', 'openwam', 'xvla', 'lingbot_vla', 'scale2act',
                          'scale2act_v2_all', 'scale2act_v2_towel', 'scale2act_v2_puzzle',
                          'scale2act_nopretrain_all'})
        self.assertEqual(client.post('/api/models/select',json={'modelId':'pi05'}).status_code,403)


if __name__=='__main__':unittest.main()
