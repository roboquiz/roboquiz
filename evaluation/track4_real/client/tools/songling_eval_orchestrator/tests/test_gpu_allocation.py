"""Per-model deployment GPU allocation; no SSH, models or robot actions."""
import copy
from pathlib import Path
import tempfile
from types import SimpleNamespace
import unittest

from tools.songling_eval_orchestrator import model_catalog as catalog
from tools.songling_eval_orchestrator.baseline_management import BaselineManager
from tools.songling_eval_orchestrator.core import ConfigStore, EvalError


class GpuAllocationTests(unittest.TestCase):
    def setUp(self):
        self.temp = tempfile.TemporaryDirectory()
        self.store = ConfigStore(Path(self.temp.name) / 'config.json')
        self.snapshot = catalog.catalog_snapshot()
        self.devices = {'openwam': 'cuda:0', 'scale2act': 'cuda:0',
                        'fastwam': 'cuda:1', 'xvla': 'cuda:1',
                        'hyvla': 'cuda:2', 'pi05': 'cuda:3'}
        self.manager = BaselineManager(SimpleNamespace(config_store=self.store), EvalError)

    def tearDown(self):
        self.temp.cleanup()

    def selection(self, model_id):
        model = next(m for m in self.snapshot['models'] if m['id'] == model_id)
        return catalog.resolve_selection(self.snapshot, model_id, model['defaultCheckpointId'])

    def managed(self, model_id='scale2act'):
        self.store.save({'a800': {'deviceByModel': self.devices}})
        return self.store.save(catalog.selection_patch(self.store.get(), self.selection(model_id)))

    def test_six_models_select_independent_devices_without_changing_map_or_input(self):
        config = self.store.save({'a800': {'device': 'cuda:7', 'deviceByModel': self.devices}})
        original = copy.deepcopy(config)
        for model_id, device in self.devices.items():
            with self.subTest(model_id=model_id):
                update = catalog.selection_patch(config, self.selection(model_id))
                self.assertEqual(update['a800']['device'], device)
                self.assertEqual(update['a800']['deviceByModel'], self.devices)
                self.assertEqual(update['a800']['sshTarget'], original['a800']['sshTarget'])
                self.assertNotIn('armMotion', update)
        self.assertEqual(config, original)

    def test_unmapped_or_legacy_model_retains_explicit_device(self):
        config = self.store.save({'a800': {'device': 'cuda:7'}})
        self.assertEqual(catalog.selection_patch(config, self.selection('pi05'))['a800']['device'], 'cuda:7')
        config = self.store.save({'a800': {'deviceByModel': {'scale2act': 'cuda:0'}}})
        self.assertEqual(catalog.selection_patch(config, self.selection('pi05'))['a800']['device'], 'cuda:7')

    def test_configuration_requires_selected_model_device_to_match_allocation(self):
        config = self.managed()
        self.manager.validate_configuration(config)
        config['a800']['device'] = 'cuda:3'
        with self.assertRaisesRegex(EvalError, 'GPU 与模型分配不一致'):
            self.manager.validate_configuration(config)

    def test_device_field_edit_updates_only_selected_model_mapping(self):
        self.managed()
        update = {'a800': {'device': 'cuda:2'}}
        self.manager.validate_update(update)
        config = self.store.save(update)
        self.assertEqual(config['a800']['device'], 'cuda:2')
        self.assertEqual(config['a800']['deviceByModel'], {**self.devices, 'scale2act': 'cuda:2'})
        self.assertEqual(catalog.selection_patch(config, self.selection('scale2act'))['a800']['device'], 'cuda:2')
        self.assertEqual(catalog.selection_patch(config, self.selection('pi05'))['a800']['device'], 'cuda:3')
        self.manager.validate_configuration(config)

    def test_selected_mapping_edit_updates_device_field_but_other_model_edit_does_not(self):
        self.managed()
        update = {'a800': {'deviceByModel': {'scale2act': 'cuda:2'}}}
        self.manager.validate_update(update)
        self.assertEqual(update['a800']['device'], 'cuda:2')
        self.manager.validate_configuration(self.store.save(update))
        update = {'a800': {'deviceByModel': {'pi05': 'cuda:1'}}}
        self.manager.validate_update(update)
        self.assertNotIn('device', update['a800'])
        self.assertEqual(self.store.save(update)['a800']['device'], 'cuda:2')

    def test_conflicting_explicit_device_and_mapping_rejected_without_saving(self):
        before = self.managed()
        with self.assertRaisesRegex(EvalError, 'GPU 字段与当前模型 GPU 分配冲突'):
            self.manager.validate_update({'a800': {'device': 'cuda:2',
                                                  'deviceByModel': {'scale2act': 'cuda:3'}}})
        self.assertEqual(self.store.get(), before)

    def test_legacy_device_form_does_not_create_a_mapping(self):
        self.store.save(catalog.selection_patch(self.store.get(), self.selection('pi05')))
        update = {'a800': {'device': 'cuda:2'}}
        self.manager.validate_update(update)
        self.assertNotIn('deviceByModel', update['a800'])
        config = self.store.save(update)
        self.manager.validate_configuration(config)
        self.assertEqual(catalog.selection_patch(config, self.selection('pi05'))['a800']['device'], 'cuda:2')

    def test_invalid_allocation_is_rejected_atomically(self):
        before = self.store.path.read_bytes() if self.store.path.exists() else None
        cases = [None, [], 'cuda:0', {'unknown_model': 'cuda:0'}, {'pi05': 0},
                 {'pi05': True}, {'pi05': 'cpu'}, {'pi05': 'cuda:-1'},
                 {'pi05': 'cuda:0\n'}, {'pi05': 'cuda:0;command'}]
        for devices in cases:
            with self.subTest(devices=devices), self.assertRaises(EvalError):
                self.store.save({'a800': {'deviceByModel': devices}})
            after = self.store.path.read_bytes() if self.store.path.exists() else None
            self.assertEqual(after, before)

    def test_direct_selection_rejects_invalid_selected_gpu(self):
        config = self.store.get()
        for devices in ([], {'scale2act': 'cpu'}, {'scale2act': False}):
            config['a800']['deviceByModel'] = devices
            with self.subTest(devices=devices), self.assertRaises(ValueError):
                catalog.selection_patch(config, self.selection('scale2act'))


if __name__ == '__main__':
    unittest.main()
