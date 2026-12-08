import json
import os
from pathlib import Path
import sys
import tempfile
import types
import unittest
from unittest import mock

import yaml

from tools.songling_eval_orchestrator.build_training_home import (
    OBSERVATION_COLUMNS, build, config_path_value, source_task_id,
)


class TrainingHomeTests(unittest.TestCase):
    def test_env_manifest_default_and_override(self):
        with mock.patch.dict(os.environ, {}, clear=True):
            self.assertEqual(config_path_value('${oc.env:TRAIN_MANIFEST,/default/train.json}'), '/default/train.json')
            with self.assertRaisesRegex(ValueError, 'no value or default'):
                config_path_value('${oc.env:TRAIN_MANIFEST}')
        with mock.patch.dict(os.environ, {'TRAIN_MANIFEST': '/actual/train.json'}):
            self.assertEqual(config_path_value('${oc.env:TRAIN_MANIFEST,/default/train.json}'), '/actual/train.json')
        with self.assertRaisesRegex(ValueError, 'Unsupported'):
            config_path_value('${untrusted:path}')

    def test_task_family_must_match_recorded_path(self):
        self.assertEqual(source_task_id({'root': '/data/agilex_T3_ID4_chongcai_/success'}), 'T3')
        with self.assertRaisesRegex(ValueError, 'mismatch'):
            source_task_id({'root': '/data/agilex_T2_ID1/success', 'task_family': 'T1'})

    def make_dataset(self, root, *, invalid=False, duplicate=False):
        checkpoint = root / 'checkpoint.safetensors'
        checkpoint.touch()
        sources, rows = [], {}
        for task, value in [('T1', .1), ('T2', .2), ('T3', .3)]:
            source_root = root / ('agilex_' + task + '_ID1') / 'success'
            (source_root / 'meta').mkdir(parents=True)
            (source_root / 'data').mkdir()
            (source_root / 'meta/info.json').write_text(json.dumps({'robot_type': 'agilex'}))
            parquet = source_root / 'data/episode.parquet'
            parquet.touch()
            row = {'episode_index': 4, 'frame_index': 0, 'timestamp': 0.}
            row.update(zip(OBSERVATION_COLUMNS, [[value] * 6, [.002], [value + .01] * 6, [.003]]))
            if invalid and task == 'T1':
                row[OBSERVATION_COLUMNS[1]] = [-.003]
            rows[str(parquet)] = [row]
            sources.append({'root': str(source_root), 'task_family': task, 'embodiment': 'agilex',
                            'task': 'Different prompt for ' + task, 'episodes': [4]})
        if duplicate:
            sources.append(sources[0].copy())
        manifest = root / 'train_manifest.json'
        manifest.write_text(json.dumps({'purpose': 'train', 'episode_count': len(sources), 'sources': sources}))
        (root / 'config.yaml').write_text(yaml.safe_dump({'dataloader': {
            'type': 'robomind_real', 'manifest': '${oc.env:UNIT_TEST_MANIFEST,' + str(manifest) + '}',
            'gripper_open_stroke': None}}))
        calls = []

        def read_table(path, columns, filters):
            calls.append((str(path), columns, filters))
            result = rows[str(path)]
            return types.SimpleNamespace(num_rows=len(result), to_pylist=lambda: result)

        parquet_module = types.ModuleType('pyarrow.parquet')
        parquet_module.read_table = read_table
        arrow_module = types.ModuleType('pyarrow')
        arrow_module.parquet = parquet_module
        return checkpoint, {'pyarrow': arrow_module, 'pyarrow.parquet': parquet_module}, calls

    def test_requested_task_selects_only_its_measurements(self):
        with tempfile.TemporaryDirectory() as temp:
            checkpoint, modules, calls = self.make_dataset(Path(temp))
            with mock.patch.dict(sys.modules, modules):
                report = build(checkpoint, [], 'T3', .08)
        self.assertEqual(report['homePose']['taskId'], 'T3')
        self.assertEqual(report['homePose']['episodeCount'], 1)
        self.assertEqual(report['homePose']['left'], [.3] * 6 + [.002])
        self.assertEqual(report['homePose']['right'], [.31] * 6 + [.003])
        self.assertEqual(len(calls), 1)
        self.assertIn('agilex_T3_ID1', calls[0][0])
        self.assertEqual(calls[0][1], ['episode_index', 'frame_index', 'timestamp'] + OBSERVATION_COLUMNS)
        self.assertEqual(calls[0][2], [('frame_index', '=', 0), ('episode_index', 'in', [4])])
        self.assertEqual(report['gripperStrokeSource'], 'explicit_argument')
        self.assertEqual(report['qualityChecks']['invalidGripperFirstFrames'], 0)

    def test_missing_stroke_requires_explicit_physical_value(self):
        with tempfile.TemporaryDirectory() as temp:
            checkpoint, modules, _ = self.make_dataset(Path(temp))
            with mock.patch.dict(sys.modules, modules):
                with self.assertRaisesRegex(ValueError, 'stroke is required'):
                    build(checkpoint, [], 'T1')

    def test_bad_physical_measurement_is_not_clamped_into_mean(self):
        with tempfile.TemporaryDirectory() as temp:
            checkpoint, modules, _ = self.make_dataset(Path(temp), invalid=True)
            with mock.patch.dict(sys.modules, modules):
                with self.assertRaisesRegex(ValueError, 'Gripper outside physical stroke'):
                    build(checkpoint, [], 'T1', .08)

    def test_duplicate_source_cannot_double_weight_mean(self):
        with tempfile.TemporaryDirectory() as temp:
            checkpoint, modules, _ = self.make_dataset(Path(temp), duplicate=True)
            with mock.patch.dict(sys.modules, modules):
                with self.assertRaisesRegex(ValueError, 'Duplicate resolved'):
                    build(checkpoint, [], 'T1', .08)


if __name__ == '__main__':
    unittest.main()
