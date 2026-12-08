"""A checkpoint switch must not silently reuse another run's normalization."""
import unittest

from tools.songling_eval_orchestrator.baseline_launch import launch_spec
from tools.songling_eval_orchestrator.model_catalog import (
    FAST_CONTINUE_RUN, FAST_RUN, FAST_PREVIOUS_RUN, PI_RUN, PI_PREVIOUS_RUN, _SPECS,
    XVLA_RUN, XVLA_BUTTON_RUN, XVLA_PREVIOUS_RUN, xvla_processor_path, runtime_assets,
)


class CheckpointAssetsTests(unittest.TestCase):
    def test_xvla_songling_continuation_uses_the_complete_processor(self):
        for checkpoint in (XVLA_BUTTON_RUN + '/ckpt-4000', XVLA_BUTTON_RUN + '/ckpt-2500',
                           XVLA_RUN + '/ckpt-4000'):
            with self.subTest(checkpoint=checkpoint):
                expected = XVLA_RUN + '/ckpt-4000_processor_complete_20261115'
                command, _, _ = launch_spec('xvla', checkpoint, 'cuda:1', 8850, '/runtime', {})
                self.assertEqual(command[command.index('--processor-path') + 1], expected)
                self.assertIn((expected, 'directory'), runtime_assets('xvla', checkpoint))
        self.assertEqual(xvla_processor_path(XVLA_PREVIOUS_RUN + '/ckpt-6000'),
                         '/mnt/gyc_ckp/benchmark2027/checkpoints/derived/real_baseline_assets_20261101/xvla')

    def test_scale2act_uses_openwam_implementation_with_its_own_checkpoint_and_port(self):
        checkpoint=_SPECS['scale2act']['recommended']
        command,env,_=launch_spec('scale2act',checkpoint,'cuda:0',8855,'/runtime',{})
        self.assertEqual(command[command.index('-m')+1],'tools.openwam_eval_server.server')
        self.assertEqual(command[command.index('--ckpt-dir')+1],checkpoint.rsplit('/',1)[0])
        self.assertEqual(command[command.index('--ckpt-name')+1],'checkpoint_step_5000.safetensors')
        self.assertEqual(command[command.index('--port')+1],'8855')
        self.assertEqual(env['CUDA_VISIBLE_DEVICES'],'0')
        self.assertTrue(env['PYTHONPATH'].startswith('/runtime'))
        with self.assertRaises(ValueError):
            launch_spec('scale2act',_SPECS['openwam']['recommended'],'cuda:0',8855,'/runtime',{})

    def test_fastwam_new_and_old_runs_keep_their_own_assets(self):
        for root, step in ((FAST_CONTINUE_RUN, '008000'), (FAST_RUN, '001000'), (FAST_PREVIOUS_RUN, '036000')):
            with self.subTest(root=root):
                checkpoint = root + '/checkpoints/weights/step_' + step + '.pt'
                command, _, _ = launch_spec('fastwam', checkpoint, 'cuda:0', 8851, '/runtime', {})
                for flag, relative in (('--config', '/config.yaml'), ('--stats', '/dataset_stats.json'),
                                       ('--fastwam-assets', '/assets'), ('--text-cache', '/text_embeds')):
                    self.assertEqual(command[command.index(flag) + 1], root + relative)

    def test_pi05_new_and_old_checkpoints_select_their_training_asset_id(self):
        for checkpoint, expected in (
                (PI_RUN + '/best_checkpoint/3000', 'robomind_songling3'),
                (PI_RUN + '/backup_checkpoints/step_002000', 'robomind_songling3'),
                (PI_RUN + '/checkpoints/2000', 'robomind_songling3'),
                (PI_PREVIOUS_RUN + '/best_checkpoint/4000', 'robomind_real3_train1500')):
            with self.subTest(checkpoint=checkpoint):
                command, env, _ = launch_spec('pi05', checkpoint, 'cuda:0', 8849, '/runtime', {})
                self.assertEqual(command[command.index('--checkpoint') + 1], checkpoint)
                self.assertEqual(command[command.index('--asset-id') + 1], expected)
                self.assertEqual(command[command.index('--config-name') + 1], 'pi05_robomind_real3_full')
                self.assertEqual(env['XLA_PYTHON_CLIENT_PREALLOCATE'], 'false')


if __name__ == '__main__':
    unittest.main()
