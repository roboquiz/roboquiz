import copy
import json
from pathlib import Path
import subprocess
import tempfile
import unittest
from types import SimpleNamespace

from tools.songling_eval_orchestrator import model_catalog as cat
from tools.songling_eval_orchestrator.baseline_launch import launch_spec
from tools.songling_eval_orchestrator.evaluation_groups import evaluation_groups


class ModelCatalogTests(unittest.TestCase):
    def setUp(self):
        self.catalog=cat.catalog_snapshot()
        self.config={'a800':{'sshTarget':'operator@gpu.example.org','sshPort':4070,'identityFile':'~/.ssh/id_ed25519'},
            'client':{'arguments':['--uri','old','--action-interface','eef','--eef-command-mode','joint-ik',
                '--chunk-execution-steps','3','--execute-actions','--ros-timeout','4'],
                'profile':{'episodeHorizon':'5000','maxEpisodeSteps':'5000'},
                'taskProfiles':{'T2':{'episodeHorizon':'1500','maxEpisodeSteps':'1500'}}},
            'armMotion':{'beforeRollout':True,'homePose':{'unchanged':True}}}

    def selection(self,mid):
        model=next(m for m in self.catalog['models'] if m['id']==mid)
        return cat.resolve_selection(self.catalog,mid,model['defaultCheckpointId'])

    def test_reviewed_models_have_distinct_and_stable_ids(self):
        self.assertEqual({m['id'] for m in self.catalog['models']},
            {'pi05','fastwam','openwam','hyvla','xvla','lingbot_vla','scale2act',
             'scale2act_v2_all','scale2act_nopretrain_all','scale2act_v2_towel','scale2act_v2_puzzle'})
        for model in self.catalog['models']:
            cp=model['checkpoints'][0]
            self.assertEqual(cp['id'],cat.checkpoint_id(model['id'],cp['path']))
            self.assertIsNone(cp['available'])

    def test_original_three_pairs_and_scale2act_candidate_remain_read_only(self):
        groups = cat.catalog_eval_groups(self.catalog)
        by_id = {group['id']: group for group in groups['groups']}
        self.assertEqual(groups['groups'][0]['id'], 'songling_group_5')
        self.assertEqual({gid: group['modelIds'] for gid, group in by_id.items()}, {
            'songling_group_1': ['hyvla', 'xvla'],
            'songling_group_2': ['pi05', 'fastwam'],
            'songling_group_3': ['openwam', 'lingbot_vla'],
            'songling_group_4': ['scale2act'],
            'songling_group_5': ['pi05', 'scale2act_v2_all', 'scale2act_nopretrain_all',
                                'scale2act_v2_towel', 'scale2act_v2_puzzle'],
        })
        self.assertEqual({gid: group['status'] for gid, group in by_id.items()}, {
            'songling_group_1': 'ready', 'songling_group_2': 'ready',
            'songling_group_3': 'tuning', 'songling_group_4': 'tuning',
            'songling_group_5': 'ready',
        })
        self.assertTrue(all(group['complete'] and len(group['models']) == len(group['modelIds'])
                            for group in by_id.values()))
        self.assertEqual(groups['selected'], None)
        historical = {group['id']: group for group in evaluation_groups()}
        paired = [model for gid in ('songling_group_1', 'songling_group_2')
                  for model in historical[gid]['models']]
        for entry in paired:
            self.assertEqual(entry['checkpointPath'], self.selection(entry['modelId'])['checkpoint']['path'])

    def test_scale2act_has_independent_identity_and_checkpoint_assets(self):
        selection = self.selection('scale2act')
        model, checkpoint = selection['model'], selection['checkpoint']
        path = cat.SCALE2ACT_RUN + '/checkpoint_step_5000.safetensors'
        self.assertEqual(model['name'], 'Scale2Act')
        self.assertEqual(model['policyFamily'], 'openwam')
        self.assertEqual(cat.policy_family('scale2act'), 'openwam')
        self.assertEqual(checkpoint['path'], path)
        self.assertEqual(checkpoint['step'], 5000)
        self.assertNotEqual(checkpoint['id'], self.selection('openwam')['checkpoint']['id'])
        self.assertFalse(cat._path_allowed('openwam', path))
        self.assertFalse(cat._path_allowed('scale2act', self.selection('openwam')['checkpoint']['path']))
        self.assertFalse(cat._path_allowed('scale2act', cat.SCALE2ACT_RUN + '/other/checkpoint_step_5000.safetensors'))
        for candidate in (path, cat.SCALE2ACT_RUN):
            inferred = cat.infer_selection({'a800': {'checkpoint': candidate}}, self.catalog)
            self.assertEqual(inferred, {'modelId': 'scale2act', 'checkpointId': checkpoint['id']})
        assets = cat.runtime_assets('scale2act', path)
        for name, kind in (('config.yaml', 'file'), ('normalization_stats.npy', 'file'), ('tokenizer', 'directory')):
            self.assertIn((cat.SCALE2ACT_RUN + '/' + name, kind), assets)
        self.assertIn((cat.REMOTE_BMK + '/OpenWAM/openwam/deploy/server.py', 'file'), assets)
        self.assertNotIn((cat.OPEN_CONTINUE_RUN + '/normalization_stats.npy', 'file'), assets)
        script = cat.remote_preflight_script(selection)
        compile(script, '<scale2act-preflight>', 'exec')
        self.assertIn("model='scale2act'", script)
        self.assertIn(repr(path), script)
        for group in evaluation_groups():
            for entry in group['models']:
                if entry['modelId'] == 'scale2act':
                    self.assertEqual(entry['checkpointPath'], path)

    def test_scale2act_full_ee_playback_preserves_horizon_and_one_cm_default(self):
        config = copy.deepcopy(self.config)
        config['client']['profile'].update(episodeHorizon='1500', maxEpisodeSteps='1500')
        config['client']['eefIkPositionToleranceMByModel'] = {'openwam': .008}
        patch = cat.selection_patch(config, self.selection('scale2act'))
        profile, args = patch['client']['profile'], patch['client']['arguments']
        self.assertEqual(patch['a800']['modelId'], 'scale2act')
        self.assertEqual(patch['a800']['remoteRepo'], cat.RUNTIME_ROOT + '/scale2act')
        self.assertEqual((patch['a800']['remotePort'], patch['a800']['localPort']), (8855, 18855))
        self.assertEqual(len({spec['port'] for spec in cat._SPECS.values()}), len(cat._SPECS))
        self.assertEqual(profile['episodeHorizon'], '1500')
        self.assertEqual(profile['maxEpisodeSteps'], '1500')
        self.assertEqual(profile['actionInterface'], 'eef')
        self.assertEqual(profile['imagePreprocessing'], 'openwam-lshape')
        self.assertEqual(profile['chunkExecutionSteps'], 'full')
        self.assertEqual(profile['eefIkMaxPositionErrorM'], '0.01')
        self.assertEqual(profile['commandPublishFrequencyHz'], '50.0')
        self.assertEqual(profile['actionPlayback'], 'eef_joint_ik_piper_interp')
        self.assertEqual(profile['playbackTimeScale'], '1')
        self.assertEqual(profile['interpolationFactor'], '5')
        self.assertEqual(profile['initialBoundaryBlendSubsteps'], '400')
        self.assertEqual(profile['boundaryBlendSubsteps'], '100')
        self.assertEqual(profile['controlFrequencyHz'], '10')
        self.assertEqual(args[args.index('--chunk-playback') + 1], 'interpolate')
        self.assertEqual(args[args.index('--eef-command-mode') + 1], 'joint-ik')
        self.assertEqual(profile['gripperInterpolation'], 'none; zero-order hold until original model waypoints')
        self.assertNotIn('--chunk-execution-steps', args)
        self.assertNotIn('armMotion', patch)
        config['client']['eefIkPositionToleranceMByModel']['scale2act'] = .007
        self.assertEqual(cat.eef_ik_position_tolerance(config, 'scale2act'), .007)
        self.assertEqual(cat.eef_ik_position_tolerance(config, 'openwam'), .008)
        self.assertEqual(cat.eef_ik_position_tolerance({}, 'openwam'), .005)

    def test_openwam_speed_two_keeps_command_rate_and_transitions(self):
        for model_id in ('openwam',):
            with self.subTest(model_id=model_id):
                config = copy.deepcopy(self.config)
                config['client']['profile'].update(episodeHorizon='1500', maxEpisodeSteps='1500')
                patch = cat.selection_patch(config, self.selection(model_id))
                profile, args = patch['client']['profile'], patch['client']['arguments']
                value = lambda flag: float(args[args.index(flag) + 1])
                frequency = value('--control-frequency')
                scale = value('--playback-time-scale')
                factor = value('--chunk-interp-factor')
                command_rate = frequency * factor / scale
                self.assertEqual(scale, 2)
                self.assertEqual(frequency / scale, 5)
                self.assertEqual(command_rate, 50)
                self.assertEqual(float(profile['commandPublishFrequencyHz']), command_rate)
                self.assertEqual(value('--chunk-initial-blend-steps') / command_rate, 8)
                self.assertEqual(value('--chunk-blend-steps') / command_rate, 2)
                self.assertEqual(profile['chunkExecutionSteps'], 'full')
                self.assertNotIn('--chunk-execution-steps', args)
                self.assertEqual(profile['episodeHorizon'], '1500')
                self.assertEqual(profile['maxEpisodeSteps'], '1500')
                self.assertEqual(config['armMotion'], self.config['armMotion'])
                self.assertNotIn('armMotion', patch)

    def test_scale2act_missing_weight_stays_unavailable_after_discovery(self):
        rows = {m['id']: [{'path': m['checkpoints'][0]['path'], 'available': m['id'] != 'scale2act'}]
                for m in self.catalog['models']}
        runner = lambda *args, **kwargs: SimpleNamespace(returncode=0, stdout=json.dumps(rows), stderr='')
        live = cat.discover_remote_catalog(self.config['a800'], runner)
        for snapshot in (live, cat.catalog_snapshot(live)):
            model = next(m for m in snapshot['models'] if m['id'] == 'scale2act')
            self.assertFalse(model['checkpoints'][0]['available'])
            with self.assertRaises(ValueError):
                cat.resolve_selection(snapshot, 'scale2act', model['defaultCheckpointId'])

    def test_songling_finetune_candidates_are_the_reviewed_defaults(self):
        hy = next(m for m in self.catalog['models'] if m['id'] == 'hyvla')
        xv = next(m for m in self.catalog['models'] if m['id'] == 'xvla')
        self.assertEqual(hy['checkpoints'][0]['path'],
                         cat.HY_LATEST_BUTTON_RUN + '/checkpoints/best_011000/model')
        self.assertEqual(hy['checkpoints'][0]['step'], 11000)
        self.assertTrue(cat._path_allowed('hyvla', cat.HY_BUTTON_RUN + '/checkpoints/best_004000/model'))
        self.assertTrue(cat._path_allowed('hyvla', cat.HY_RUN + '/model'))
        self.assertTrue(cat._path_allowed('hyvla',
                                          cat.HY_RETRY_RUN + '/checkpoints/latest_000500/model'))
        self.assertTrue(cat._path_allowed('hyvla',
                                          cat.HY_PREVIOUS_RUN + '/checkpoints/best_007500/model'))
        self.assertTrue(cat._path_allowed('hyvla',
                                          cat.HY_PREVIOUS_RUN + '/checkpoints/latest_008000/model'))
        self.assertFalse(cat._path_allowed('hyvla',
                                           cat.HY_PREVIOUS_RUN + '/checkpoints/final_008000/model'))
        self.assertEqual(xv['checkpoints'][0]['path'], cat.XVLA_BUTTON_RUN + '/ckpt-4000')
        self.assertEqual(xv['checkpoints'][0]['step'], 4000)
        self.assertTrue(cat._path_allowed('xvla', cat.XVLA_BUTTON_RUN + '/ckpt-2500'))
        self.assertTrue(cat._path_allowed('xvla', cat.XVLA_RUN + '/ckpt-4000'))
        self.assertFalse(cat._checkpoint('xvla', cat.XVLA_RUN + '/ckpt-4000')['recommended'])
        self.assertTrue(cat._path_allowed('xvla', cat.XVLA_PREVIOUS_RUN + '/ckpt-6000'))
        self.assertIn('step 4000', xv['validation'])
        self.assertIn('step 11000', hy['validation'])
        for model in (hy, xv):
            self.assertIn('button-only', model['validation'])
            self.assertIn('button-only', model['checkpoints'][0]['label'])
        self.assertNotIn('最优', xv['validation'])
        self.assertIn('验证回升', xv['checkpoints'][0]['label'])
        self.assertIn('用户指定', xv['checkpoints'][0]['label'])
        self.assertNotIn('推荐权重', xv['checkpoints'][0]['label'])
        self.assertNotIn('7500', hy['validation'])

    def test_hyvla_export_keeps_reviewed_step_after_remote_and_cache_refresh(self):
        rows = {m['id']: [{'path': m['checkpoints'][0]['path'], 'available': True}]
                for m in self.catalog['models']}
        rows['hyvla'].append({'path': cat.HY_RETRY_RUN + '/checkpoints/latest_000500/model',
                              'available': True})
        rows['hyvla'].append({'path': cat.HY_RUN + '/model', 'available': True})
        runner = lambda *args, **kwargs: SimpleNamespace(returncode=0, stdout=json.dumps(rows), stderr='')
        live = cat.discover_remote_catalog(self.config['a800'], runner)
        for snapshot in (live, cat.catalog_snapshot(live)):
            hy = next(m for m in snapshot['models'] if m['id'] == 'hyvla')
            selected = cat.resolve_selection(snapshot, 'hyvla', hy['defaultCheckpointId'])['checkpoint']
            self.assertEqual(selected['path'], cat.HY_LATEST_BUTTON_RUN + '/checkpoints/best_011000/model')
            self.assertEqual(selected['step'], 11000)
            self.assertEqual(selected['label'], 'step 11000 · 推荐权重 · button-only · T1 按钮')
            old = next(cp for cp in hy['checkpoints'] if cp['path'].startswith(cat.HY_RETRY_RUN + '/'))
            self.assertEqual(old['step'], 500)
            self.assertFalse(old['recommended'])
            seed = next(cp for cp in hy['checkpoints'] if cp['path'] == cat.HY_RUN + '/model')
            self.assertEqual(seed['step'], 1500)
            self.assertNotIn('button-only', seed['label'])

    def test_songling_joint_defaults_keep_previous_checkpoints_available(self):
        fast = self.selection('fastwam')['checkpoint']
        pi = self.selection('pi05')['checkpoint']
        self.assertEqual(fast['path'], cat.FAST_CONTINUE_RUN + '/checkpoints/weights/step_015000.pt')
        self.assertEqual(fast['step'], 15000)
        self.assertEqual(pi['path'], cat.PI_RUN + '/checkpoints/15000')
        self.assertEqual(pi['step'], 15000)
        self.assertTrue(cat._path_allowed('fastwam', cat.FAST_CONTINUE_RUN + '/evaluation_checkpoints/step_008000.pt'))
        self.assertTrue(cat._path_allowed('pi05', cat.PI_RUN + '/best_checkpoint/3000'))
        self.assertTrue(cat._path_allowed('fastwam', cat.FAST_RUN + '/evaluation_checkpoints/step_005000.pt'))
        self.assertTrue(cat._path_allowed('fastwam', cat.FAST_RUN + '/checkpoints/weights/step_002000.pt'))
        self.assertTrue(cat._path_allowed('fastwam',
                                         cat.FAST_PREVIOUS_RUN + '/checkpoints/weights/step_036000.pt'))
        self.assertTrue(cat._path_allowed('pi05', cat.PI_PREVIOUS_RUN + '/best_checkpoint/4000'))
        self.assertTrue(cat._path_allowed('pi05', cat.PI_RUN + '/checkpoints/2000'))
        self.assertTrue(cat._path_allowed('pi05', cat.PI_RUN + '/backup_checkpoints/step_002000'))
        self.assertFalse(cat._path_allowed('fastwam', cat.FAST_RUN + '/checkpoints/weights/other/step_001000.pt'))
        self.assertFalse(cat._path_allowed('fastwam', cat.FAST_CONTINUE_RUN + '/checkpoints/state/step_015000'))
        self.assertFalse(cat._path_allowed('pi05', cat.PI_RUN + '/checkpoints/2000/params'))
        self.assertFalse(cat._path_allowed('pi05', cat.PI_RUN + '/backup_checkpoints/step_002000/params'))
        self.assertFalse(cat._path_allowed('pi05', cat.PI_RUN + '/backup_checkpoints/other'))
        historical = next(group for group in cat.catalog_eval_groups(self.catalog)['groups']
                          if group['id'] == 'songling_group_2')
        self.assertEqual(historical['status'], 'ready')
        self.assertIn('15000', historical['description'])

    def test_openwam_songling_checkpoint_keeps_old_run_and_ee_override(self):
        selection = self.selection('openwam')
        checkpoint = selection['checkpoint']
        self.assertEqual(checkpoint['path'], cat.OPEN_LATEST_RUN + '/checkpoint_step_16000.safetensors')
        self.assertEqual(checkpoint['step'], 16000)
        self.assertTrue(cat._path_allowed('openwam', cat.OPEN_CONTINUE_RUN + '/checkpoint_step_20000.safetensors'))
        self.assertTrue(cat._path_allowed('openwam',
                                         cat.OPEN_PREVIOUS_RUN + '/checkpoint_step_30000.safetensors'))
        self.assertFalse(cat._path_allowed('openwam',
                                          cat.OPEN_RUN + '/other/checkpoint_step_6000.safetensors'))
        current = copy.deepcopy(self.config)
        current['client']['eefIkPositionToleranceMByModel'] = {'openwam': .01}
        update = cat.selection_patch(current, selection)
        args = update['client']['arguments']
        self.assertEqual(args[args.index('--action-interface') + 1], 'eef')
        self.assertEqual(args[args.index('--eef-ik-max-position-error-m') + 1], '0.01')
        grouped = next(m for g in evaluation_groups() for m in g['models'] if m['modelId'] == 'openwam')
        self.assertEqual(grouped['checkpointPath'], checkpoint['path'])
        for root, step in ((cat.OPEN_CONTINUE_RUN, 20000), (cat.OPEN_RUN, 6000), (cat.OPEN_PREVIOUS_RUN, 30000)):
            cp = root + '/checkpoint_step_' + str(step) + '.safetensors'
            assets = cat.runtime_assets('openwam', cp)
            self.assertIn((root + '/normalization_stats.npy', 'file'), assets)
            self.assertIn((root + '/config.yaml', 'file'), assets)
            self.assertIn((root + '/tokenizer', 'directory'), assets)
            command, _, _ = launch_spec('openwam', cp, 'cuda:0', 8848, '/runtime', {})
            self.assertEqual(command[command.index('--ckpt-dir') + 1], root)
            self.assertEqual(command[command.index('--ckpt-name') + 1], Path(cp).name)

    def test_fastwam_launch_and_preflight_use_the_checkpoint_runs_assets(self):
        for checkpoint, run in (
            (cat.FAST_CONTINUE_RUN + '/evaluation_checkpoints/step_008000.pt', cat.FAST_CONTINUE_RUN),
            (cat.FAST_CONTINUE_RUN + '/checkpoints/weights/step_008000.pt', cat.FAST_CONTINUE_RUN),
            (cat.FAST_RUN + '/evaluation_checkpoints/step_005000.pt', cat.FAST_RUN),
            (cat.FAST_RUN + '/checkpoints/weights/step_001000.pt', cat.FAST_RUN),
            (cat.FAST_PREVIOUS_RUN + '/checkpoints/weights/step_036000.pt', cat.FAST_PREVIOUS_RUN),
        ):
            command, _, _ = launch_spec('fastwam', checkpoint, 'cuda:0', 8851, '/tmp/runtime', {})
            self.assertEqual(cat.fastwam_training_run(checkpoint), run)
            for flag, suffix in (('--config', '/config.yaml'), ('--stats', '/dataset_stats.json'),
                                 ('--fastwam-assets', '/assets'), ('--text-cache', '/text_embeds')):
                self.assertEqual(command[command.index(flag) + 1], run + suffix)
            assets = cat.runtime_assets('fastwam', checkpoint)
            self.assertIn((run + '/config.yaml', 'file'), assets)
            self.assertIn((run + '/dataset_stats.json', 'file'), assets)
            self.assertIn((run + '/assets/vae_full_state.pt', 'file'), assets)
        with self.assertRaises(ValueError):
            cat.fastwam_training_run('/tmp/unknown/step_001000.pt')

    def test_pi05_preflight_uses_checkpoint_local_normalization_asset_id(self):
        for checkpoint, asset_id in (
            (cat.PI_RUN + '/best_checkpoint/3000', 'robomind_songling3'),
            (cat.PI_RUN + '/backup_checkpoints/step_002000', 'robomind_songling3'),
            (cat.PI_RUN + '/checkpoints/2000', 'robomind_songling3'),
            (cat.PI_PREVIOUS_RUN + '/best_checkpoint/4000', 'robomind_real3_train1500'),
        ):
            self.assertEqual(cat.pi05_asset_id(checkpoint), asset_id)
            self.assertIn((checkpoint + '/assets/' + asset_id + '/norm_stats.json', 'file'),
                          cat.runtime_assets('pi05', checkpoint))
            command, _, _ = launch_spec('pi05', checkpoint, 'cuda:0', 8849, '/tmp/runtime', {})
            self.assertEqual(command[command.index('--asset-id') + 1], asset_id)
            self.assertEqual(command[command.index('--checkpoint') + 1], checkpoint)
        with self.assertRaises(ValueError):
            cat.pi05_asset_id('/tmp/unknown/2000')

    def test_pi05_selected_latest_remains_default_across_remote_and_cached_discovery(self):
        rows = {m['id']: [{'path': m['checkpoints'][0]['path'], 'available': True}]
                for m in self.catalog['models']}
        rows['pi05'].append({'path': cat.PI_RUN + '/checkpoints/3000', 'available': True})
        rows['pi05'].append({'path': cat.PI_RUN + '/backup_checkpoints/step_002000', 'available': True})
        runner = lambda *args, **kwargs: SimpleNamespace(returncode=0, stdout=json.dumps(rows), stderr='')
        live = cat.discover_remote_catalog(self.config['a800'], runner)
        for snapshot in (live, cat.catalog_snapshot(live)):
            model = next(m for m in snapshot['models'] if m['id'] == 'pi05')
            selected = cat.resolve_selection(snapshot, 'pi05', model['defaultCheckpointId'])
            checkpoint = selected['checkpoint']
            self.assertEqual(checkpoint['path'], cat.PI_RUN + '/checkpoints/15000')
            self.assertEqual(checkpoint['step'], 15000)
            self.assertTrue(checkpoint['available'])
            script = cat.remote_preflight_script(selected)
            self.assertIn(checkpoint['path'] + '/assets/robomind_songling3/norm_stats.json', script)
            self.assertNotIn('/checkpoints/2000', script)

    def test_switch_clears_eef_flags_without_enabling_hardware_or_changing_horizons(self):
        before=copy.deepcopy(self.config)
        patch=cat.selection_patch(self.config,self.selection('pi05'))
        args=patch['client']['arguments']
        self.assertNotIn('--eef-command-mode',args)
        self.assertNotIn('--chunk-execution-steps',args)
        self.assertEqual(args[args.index('--action-interface')+1],'joint')
        self.assertEqual(args.count('--execute-actions'),1)
        self.assertEqual(patch['client']['taskProfiles'],before['client']['taskProfiles'])
        self.assertEqual(patch['client']['profile']['episodeHorizon'],'5000')
        self.assertEqual(self.config,before)
        self.assertNotIn('armMotion',patch)
        self.config['client']['arguments']=[]
        self.assertNotIn('--execute-actions',cat.selection_patch(self.config,self.selection('xvla'))['client']['arguments'])

    def test_native_rates_and_preprocess_match_all_servers(self):
        for mid in ('pi05','fastwam','openwam','hyvla','xvla','lingbot_vla','scale2act'):
            p=cat.selection_patch(self.config,self.selection(mid));args=p['client']['arguments'];profile=p['client']['profile']
            self.assertEqual(args.count('--action-interface'),1)
            self.assertEqual(args[args.index('--image-preprocess')+1], 'openwam-lshape' if cat.policy_family(mid)=='openwam' else 'raw')
            self.assertAlmostEqual(float(profile['commandPublishFrequencyHz']),50.)
            self.assertAlmostEqual(float(profile['controlFrequencyHz'])*float(profile['modelWaypointDtSec']),1.)
        self.assertEqual(cat.selection_patch(self.config,self.selection('hyvla'))['client']['profile']['controlFrequencyHz'],'30')

    def test_temporary_ik_tolerance_is_scoped_to_one_model_and_survives_reselection(self):
        self.config['client']['eefIkPositionToleranceMByModel'] = {'xvla': .008}
        self.config['client']['arguments'] += ['--eef-ik-max-position-error-m', '0.1']
        patch = cat.selection_patch(self.config, self.selection('xvla'))
        args = patch['client']['arguments']
        self.assertEqual(args.count('--eef-ik-max-position-error-m'), 1)
        self.assertEqual(args[args.index('--eef-ik-max-position-error-m') + 1], '0.008')
        self.assertEqual(patch['client']['profile']['eefIkMaxPositionErrorM'], '0.008')
        self.assertIn('8mm/3deg', patch['client']['profile']['safetyThreshold'])
        self.assertIn('temporary', patch['client']['profile']['safetyThreshold'])
        current = {**self.config, **patch}
        other = cat.selection_patch(current, self.selection('openwam'))
        self.assertEqual(other['client']['profile']['eefIkMaxPositionErrorM'], '0.005')
        self.assertNotIn('temporary', other['client']['profile']['safetyThreshold'])
        joint = cat.selection_patch(current, self.selection('pi05'))
        self.assertNotIn('--eef-ik-max-position-error-m', joint['client']['arguments'])
        self.assertEqual(joint['client']['profile']['eefIkMaxPositionErrorM'], '')
        restored = cat.selection_patch({**self.config, **joint}, self.selection('xvla'))
        self.assertEqual(restored['client']['profile']['eefIkMaxPositionErrorM'], '0.008')
        self.assertNotIn('armMotion', restored)

    def test_invalid_ik_override_cannot_produce_a_client_launch(self):
        for bad in (0, -.001, float('nan'), float('inf'), True, '0.008'):
            with self.subTest(bad=bad):
                self.config['client']['eefIkPositionToleranceMByModel'] = {'xvla': bad}
                with self.assertRaises(ValueError):
                    cat.selection_patch(self.config, self.selection('xvla'))
        for overrides in ([], {'pi05': .008}, {'unknown': .008}):
            self.config['client']['eefIkPositionToleranceMByModel'] = overrides
            with self.assertRaises(ValueError):
                cat.selection_patch(self.config, self.selection('xvla'))

    def test_reject_foreign_path_or_model_mismatched_id(self):
        with self.assertRaises(ValueError):cat.resolve_selection(self.catalog,'pi05',self.selection('xvla')['checkpoint']['id'])
        changed=copy.deepcopy(self.catalog);changed['models'][0]['checkpoints'][0]['path']='/tmp/arbitrary'
        with self.assertRaises(ValueError):cat.resolve_selection(changed,'hyvla',changed['models'][0]['checkpoints'][0]['id'])
        self.assertFalse(cat._path_allowed('xvla',cat.XVLA_RUN+'/ckpt-30000/../../secret'))
        self.assertFalse(cat._path_allowed('pi05',cat.PI_RUN+'/checkpoints/a/b'))

    def test_discovery_missing_weight_remains_unavailable_in_snapshot(self):
        rows={m['id']:[{'path':m['checkpoints'][0]['path'],'available':m['id']!='hyvla'}] for m in self.catalog['models']}
        def runner(command,**kw):
            self.assertEqual(command[-1],'python3 -');self.assertIn('def valid',kw['input'])
            return SimpleNamespace(returncode=0,stdout=json.dumps(rows),stderr='')
        live=cat.discover_remote_catalog(self.config['a800'],runner)
        self.assertFalse(live['stale'])
        snapshot=cat.catalog_snapshot(live)
        self.assertFalse(snapshot['stale']);self.assertFalse(snapshot['models'][0]['checkpoints'][0]['available'])
        with self.assertRaises(ValueError):cat.resolve_selection(snapshot,'hyvla',snapshot['models'][0]['defaultCheckpointId'])

    def test_remote_failure_is_not_reported_as_empty_success(self):
        with self.assertRaises(RuntimeError):cat.discover_remote_catalog(self.config['a800'],lambda *a,**k:SimpleNamespace(returncode=255,stderr='timeout',stdout=''))

    def test_launcher_keeps_exact_file_identity_and_is_fixed_registry_only(self):
        for mid in ('pi05','fastwam','openwam','hyvla','xvla','lingbot_vla','scale2act'):
            s=self.selection(mid);cmd,env,cwd=launch_spec(mid,s['checkpoint']['path'],'cuda:2',8899,'/tmp/runtime',{})
            self.assertEqual(env['CUDA_VISIBLE_DEVICES'],'2')
            self.assertEqual(env['PYTHONPATH'].split(':')[0],'/tmp/runtime')
            self.assertIn('--port',cmd);self.assertEqual(cmd[-1],'8899')
            if cat.policy_family(mid)=='openwam':
                self.assertEqual(cmd[cmd.index('--ckpt-name')+1],Path(s['checkpoint']['path']).name)
                self.assertEqual(cmd[cmd.index('--ckpt-dir')+1],str(Path(s['checkpoint']['path']).parent))
            else:self.assertIn(s['checkpoint']['path'],cmd)
        with self.assertRaises(ValueError):launch_spec('xvla','/tmp/unknown','cuda:0',1,'/tmp',{})

    def test_xvla_launch_and_preflight_use_each_runs_training_metadata(self):
        for checkpoint, metadata in (
            (cat.XVLA_BUTTON_RUN + '/ckpt-2500', cat.XVLA_BUTTON_TRAINING_METADATA),
            (cat.XVLA_RUN + '/ckpt-4000', cat.XVLA_TRAINING_METADATA),
            (cat.XVLA_PREVIOUS_RUN + '/ckpt-6000', cat.XVLA_TRAINING_METADATA),
            (cat.XVLA_PREVIOUS_RUN + '/ckpt-8000', cat.XVLA_TRAINING_METADATA),
        ):
            command, _, _ = launch_spec('xvla', checkpoint, 'cuda:0', 8850, '/tmp/runtime', {})
            self.assertEqual(command[command.index('--training-metadata') + 1], metadata)
            selection = copy.deepcopy(self.selection('xvla'))
            selection['checkpoint']['path'] = checkpoint
            preflight = cat.remote_preflight_script(selection)
            self.assertIn(repr((metadata, 'file')), preflight)
            if checkpoint.startswith(cat.XVLA_BUTTON_RUN + '/'):
                self.assertNotIn(repr((cat.XVLA_TRAINING_METADATA, 'file')), preflight)
            else:
                self.assertNotIn('button_only_20261115', preflight)
            self.assertNotIn('robomind_real3_20261101/xvla_meta/train.json', preflight)
            self.assertNotIn('robomind_real3_20261101/xvla_meta/train.json', ' '.join(command))
        with self.assertRaises(ValueError):
            cat.xvla_training_metadata('/tmp/unreviewed/ckpt-4000')

    def test_bash_wrappers_find_shared_runtime_and_no_interpolated_browser_command(self):
        with tempfile.TemporaryDirectory() as temp:
            for name,text in cat.launcher_files().items():
                p=Path(temp)/name;p.parent.mkdir(parents=True,exist_ok=True);p.write_text(text)
                r=subprocess.run(['bash','-n',str(p)],capture_output=True)
                self.assertEqual(r.returncode,0,r.stderr)
                self.assertIn('/../..',text);self.assertIn('--model-id',text)

    def test_preflight_checks_assets_before_new_runtime_is_deployed(self):
        code=cat.remote_preflight_script(self.selection('lingbot_vla'))
        compile(code,'<preflight>','exec')
        self.assertNotIn(cat.RUNTIME_ROOT,code)
        self.assertIn('model.safetensors.index.json',code)
        self.assertIn(cat.LING_CUDNN_LIB+'/libcudnn.so.9',code)

    def test_only_ling_uses_the_exact_validated_cudnn_binding(self):
        for mid in ('pi05','fastwam','openwam','hyvla','xvla','lingbot_vla','scale2act'):
            _,env,_=launch_spec(mid,self.selection(mid)['checkpoint']['path'],'cuda:6',18854,'/tmp/runtime',{})
            if mid=='lingbot_vla':
                self.assertEqual(env['LD_PRELOAD'],cat.LING_CUDNN_LIB+'/libcudnn.so.9')
                self.assertEqual(env['LD_LIBRARY_PATH'],cat.LING_CUDNN_LIB+':/usr/local/nvidia/lib:/usr/local/nvidia/lib64')
                self.assertEqual(env['LINGBOT_EXPECTED_CUDNN_VERSION'],'90701')
            else:self.assertNotIn('LD_PRELOAD',env)


if __name__=='__main__':unittest.main()
