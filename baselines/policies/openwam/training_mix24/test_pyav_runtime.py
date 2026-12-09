"""Callback-policy regressions, optional real-data parity and worker tests."""
import json
import os
from pathlib import Path
import subprocess
import sys
from types import SimpleNamespace
import tempfile
import unittest
from unittest.mock import patch

import pyav_runtime
from pyav_debug_campaign import atomic_json, control_reached_data, wait_nodes


class FakeLogging:
    def __init__(self):
        self.level = 8
        self.calls = []

    def get_level(self):
        return self.level

    def set_level(self, value):
        self.calls.append(value)
        self.level = value


class PolicyTests(unittest.TestCase):
    def setUp(self):
        self.logging = FakeLogging()
        self.fake_av = SimpleNamespace(logging=self.logging)
        self.modules = patch.dict('sys.modules', {'av': self.fake_av})
        self.modules.start()
        self.environ = patch.dict(os.environ, {'OPENWAM_PYAV_LOGGING': 'disabled'})
        self.environ.start()

    def tearDown(self):
        self.environ.stop()
        self.modules.stop()

    def test_disable_and_repair_later_reenable(self):
        reader = SimpleNamespace(decode_frames=lambda *a, **kw: (a, kw))
        pyav_runtime.install_decoder_guard(reader)
        self.assertEqual(reader.decode_frames('file', [1], tolerance=.02), (('file', [1]), {'tolerance': .02}))
        self.assertIsNone(self.logging.level)
        self.logging.level = 8  # emulate a lazy upstream import
        reader.decode_frames('file', [1])
        self.assertIsNone(self.logging.level)
        self.assertEqual(self.logging.calls, [None, None])

    def test_original_control_does_not_change_callback(self):
        with patch.dict(os.environ, {'OPENWAM_PYAV_LOGGING': 'original'}):
            self.assertEqual(pyav_runtime.configure_logging(), 'original')
        self.assertEqual(self.logging.level, 8)
        self.assertFalse(self.logging.calls)

    def test_invalid_policy_is_not_silently_ignored(self):
        with patch.dict(os.environ, {'OPENWAM_PYAV_LOGGING': 'typo'}):
            with self.assertRaises(ValueError):
                pyav_runtime.configure_logging()

    def test_fastwam_uses_its_own_policy_without_stacking_guards(self):
        reader = SimpleNamespace(decode_frames=lambda *_: 'unchanged')
        pyav_runtime.install_decoder_guard(reader)
        with patch.dict(os.environ, {'FASTWAM_PYAV_LOGGING': 'original'}):
            pyav_runtime.install_decoder_guard(reader, env_key='FASTWAM_PYAV_LOGGING')
            self.assertEqual(reader.decode_frames(), 'unchanged')
            self.assertEqual(self.logging.level, 8)
            self.assertFalse(self.logging.calls)
        with patch.dict(os.environ, {'FASTWAM_PYAV_LOGGING': 'disabled'}):
            self.assertEqual(reader.decode_frames(), 'unchanged')
            self.assertIsNone(self.logging.level)
            self.assertEqual(self.logging.calls, [None])

    def test_decoder_install_is_idempotent(self):
        reader = SimpleNamespace(decode_frames=lambda *_: None)
        pyav_runtime.install_decoder_guard(reader)
        first = reader.decode_frames
        pyav_runtime.install_decoder_guard(reader)
        self.assertIs(reader.decode_frames, first)

    def test_decoder_errors_are_not_swallowed(self):
        def bad(*_):
            raise ValueError('invalid timestamp')
        reader = SimpleNamespace(decode_frames=bad)
        pyav_runtime.install_decoder_guard(reader)
        with self.assertRaisesRegex(ValueError, 'invalid timestamp'):
            reader.decode_frames('file', [1])

    def test_node_barrier_and_control_failure_scope(self):
        root = Path(tempfile.mkdtemp(prefix='ow-pyav-coord.'))
        for node in range(2):
            atomic_json(root/'coord'/f'node{node}.json', {'node': node})
        self.assertEqual(wait_nodes(root/'coord', timeout=0), [{'node': 0}, {'node': 1}])
        self.assertFalse(control_reached_data(root))
        for node in range(2):
            for stage in ('preflight', 'rdma', 'communication', 'data'):
                atomic_json(root/f'artifacts/_launch/node{node}/run.test/evidence/{stage}/stage_result.json',
                            {'stage': stage, 'node': str(node), 'exit_code': 1 if stage == 'data' else 0})
        self.assertTrue(control_reached_data(root))
        atomic_json(root/'artifacts/_launch/node0/run.test/evidence/rdma/stage_result.json',
                    {'stage': 'rdma', 'node': '0', 'exit_code': 1})
        self.assertFalse(control_reached_data(root))

    def test_two_node_campaign_continues_after_control_failure(self):
        root = Path(tempfile.mkdtemp(prefix='ow-pyav-pair.'))
        code = r'''
import os, sys
from pathlib import Path
from types import SimpleNamespace
import pyav_debug_campaign as campaign
node = int(os.environ['NODE_RANK'])
def fake_run(command, env):
    control = env['OPENWAM_PYAV_LOGGING'] == 'original'
    job = Path(env['OW_DEBUG_OUTPUT_ROOT'])/'mock-master_23456'
    for stage in ('preflight', 'rdma', 'communication', 'data'):
        path = job/f'artifacts/_launch/node{node}/run.test/evidence/{stage}/stage_result.json'
        campaign.atomic_json(path, {'node': str(node), 'stage': stage,
                                   'exit_code': 1 if control and stage == 'data' else 0})
    if not control:
        assert env['OW_DEBUG_PLAN'] == 'data-real'
        assert env['OW_DEBUG_CHECKPOINT'] == '0'
        coord = Path(os.environ['OW_PYAV_OUTPUT_ROOT'])/'mock-master_23456/_coord/control'
        assert (coord/'node0.json').is_file() and (coord/'node1.json').is_file()
    return SimpleNamespace(returncode=1 if control else 0)
campaign.subprocess.run = fake_run
sys.argv = ['campaign', '--with-control']
campaign.main()
'''
        common = dict(os.environ, MASTER_ADDR='mock-master', MASTER_PORT='23456',
                      OW_PYAV_OUTPUT_ROOT=str(root), OW_PYAV_DATA_STEPS='1', OW_PYAV_TRAIN_STEPS='1',
                      OW_PYAV_CONTROL_STEPS='1')
        common.pop('DRY_RUN', None)
        children = [subprocess.Popen([sys.executable, '-c', code], cwd=Path(__file__).parent,
                                    env=dict(common, NODE_RANK=str(node)), stdout=subprocess.PIPE,
                                    stderr=subprocess.PIPE, text=True) for node in range(2)]
        try:
            for child in children:
                stdout, stderr = child.communicate(timeout=20)
                self.assertEqual(child.returncode, 0, stdout+stderr)
                self.assertIn('[CONTROL FAILED]', stdout)
                self.assertIn('[PYAV PHASE PASS]', stdout)
            summary = json.loads((root/'mock-master_23456/campaign_summary.json').read_text())
            self.assertEqual([r['exit_code'] for r in summary['phases']['control']['statuses']], [1, 1])
            self.assertEqual([r['exit_code'] for r in summary['phases']['guarded']['statuses']], [0, 0])
        finally:
            for child in children:
                if child.poll() is None:
                    child.terminate(); child.wait(timeout=5)


def actual_dataset():
    from mix24_dataset import OpenWAMMix24Dataset
    root = Path((os.environ.get("ROBOQUIZ_DATA_ROOT") or os.environ.get("ROBOEXAM_DATA_ROOT", "./data")))
    return OpenWAMMix24Dataset(root, root/'meta/consumption_stats_ee20_affine.v1.json',
                              './upstream_sources')


def check_real_parity():
    import av
    import numpy as np
    import torch
    dataset = actual_dataset()
    for index in (0, 761590, 53157):
        os.environ['OPENWAM_PYAV_LOGGING'] = 'original'
        av.logging.set_level(av.logging.FATAL)
        original = dataset[index]
        os.environ['OPENWAM_PYAV_LOGGING'] = 'disabled'
        guarded = dataset[index]
        assert av.logging.get_level() is None
        for key in ('action', 'action_mask', 'proprio', 'proprio_mask', 'video_mask'):
            assert torch.equal(original[key], guarded[key]), (index, key)
        assert original['prompt'] == guarded['prompt']
        assert original['episode_index'] == guarded['episode_index']
        assert all(np.array_equal(np.asarray(a), np.asarray(b))
                   for a, b in zip(original['video'], guarded['video']))
        print(f'[PYAV BITWISE PASS] index={index} episode={guarded["episode_index"]}', flush=True)


class ReenabledCallbackDataset:
    """Emulate a late import resetting the callback inside every worker call."""
    def __init__(self, dataset):
        self.dataset = dataset

    def __len__(self):
        return 12

    def __getitem__(self, index):
        import av
        av.logging.set_level(av.logging.FATAL)
        row = self.dataset[(761590, 53157, 0)[index % 3]]
        assert av.logging.get_level() is None, 'Worker callback guard did not run'
        return row


def check_workers(context):
    import torch
    from openwam.dataloader.collate import openwam_collate
    os.environ['OPENWAM_PYAV_LOGGING'] = 'disabled'
    os.environ['TMPDIR'] = tempfile.mkdtemp(prefix='ow-pyav-workers.')
    tempfile.tempdir = None
    dataset = ReenabledCallbackDataset(actual_dataset())
    loader = torch.utils.data.DataLoader(dataset, batch_size=2, num_workers=2,
                 multiprocessing_context=context, collate_fn=openwam_collate, timeout=60)
    count = sum(len(batch) for batch in loader)
    assert count == 12
    print(f'[PYAV WORKERS PASS] context={context} workers=2 samples={count}; repeated re-enable repaired', flush=True)


if __name__ == '__main__':
    import sys
    if '--data' in sys.argv:
        check_real_parity()
    elif '--workers' in sys.argv:
        check_workers(sys.argv[sys.argv.index('--workers')+1])
    else:
        unittest.main()
