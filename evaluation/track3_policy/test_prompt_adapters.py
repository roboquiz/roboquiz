import unittest
from types import SimpleNamespace
from unittest.mock import patch
import numpy as np

from Metrics.prompt_adapter import PromptAdapter
from Metrics.button_visual import COLORS


class FakeRM:
    def __init__(self):
        self.now = 0
        self.rows = []
        self.coverage = {}
        self.opened = True
        self.home = True
        self.ratios = {'left_button': 1, 'right_button': 1}
        self._subtask_event_sink = True

    def __getattr__(self, name):
        if name.startswith('is_') or name == 'all_robot_back_to_origin':
            return lambda **args: (name, args)
        raise AttributeError(name)

    def check_once(self, check, index, observational=True):
        if isinstance(check, list):
            return any(self.check_once(x, index) for x in check)
        name, args = check
        if name in ('is_A_covered_by_any_of_B', 'is_A_not_covered_by_any_of_B'):
            covered = self.coverage.get(args['label_A']) in args['label_B_list']
            return covered if name == 'is_A_covered_by_any_of_B' else not covered
        if name == 'is_all_gripper_open':
            return self.opened
        if name == 'all_robot_back_to_origin':
            return self.home
        if name == 'is_joint_position_below_ratio':
            return self.ratios[args['label']] < args['percentage']
        if name == 'is_joint_position_above_ratio':
            return self.ratios[args['label']] > args['percentage']
        return True

    def _without_predicate(self, checks, predicate):
        return [x for x in checks if x[0] != predicate]

    def _emit_subtask(self, index, row):
        self.rows.append(row)

    def _subtask_time(self):
        return self.now

    def _describe(self, checks):
        return str(checks)

    def _mark_env_failed(self, index):
        self.env.success[index] = False


class AdapterTests(unittest.TestCase):
    def make(self, task, layout, manifest, initial=None):
        rm = FakeRM()
        env = SimpleNamespace(task_name=task, reward_manager=rm, success=[True])
        rm.env = env
        with patch('Metrics.prompt_adapter.load_episode', return_value=(layout, manifest, initial or {})), \
                patch('Metrics.prompt_adapter.B09ButtonVisuals') as visual_class:
            adapter = PromptAdapter(env, 0)
        adapter.test_visual = visual_class.return_value
        return adapter, rm

    def cover(self):
        records = [{'label': c, 'default_pos': [x, 0, 0]} for x, c in enumerate(['blue', 'green', 'red'])]
        records += [{'label': 'cup' + str(i)} for i in range(3)]
        return self.make('cover_blocks', {'Rigid': {'item': records}},
                         {'instruction': 'Cover, then uncover them in the order: green, blue, red.'})

    def test_cover_uses_actual_cup_and_prompt_order(self):
        adapter, rm = self.cover()
        adapter.step()
        for time, color, cup in [(1, 'blue', 'cup2'), (2, 'green', 'cup0'), (3, 'red', 'cup1')]:
            rm.now = time
            rm.coverage[color] = cup
            adapter.step()
        transitions = [x for x in rm.rows if x['kind'] == 'goal_transition']
        self.assertEqual(transitions[-1]['next_target_objects'], ['cup0'])
        for time, color in [(4, 'green'), (5, 'blue'), (6, 'red')]:
            rm.now = time
            rm.coverage.pop(color)
            adapter.step()
        self.assertEqual(adapter.reward, 1)
        self.assertEqual(adapter.score, 100)

    def test_cover_wrong_uncover_cannot_repair(self):
        adapter, rm = self.cover()
        adapter.step()
        for time, color in enumerate(['blue', 'green', 'red'], 1):
            rm.now = time
            rm.coverage[color] = 'cup' + str(time - 1)
            adapter.step()
        rm.now = 4
        rm.coverage.pop('red')
        adapter.step()
        rm.now = 5
        rm.coverage['red'] = 'cup2'
        adapter.step()
        for time, color in enumerate(['green', 'blue', 'red'], 6):
            rm.now = time
            rm.coverage.pop(color)
            adapter.step()
        self.assertEqual(adapter.score, 5)
        self.assertEqual(adapter.reward, 0)

    def test_gripper_release_does_not_fake_uncover(self):
        adapter, rm = self.cover()
        adapter.step()
        rm.now, rm.opened = 1, False
        adapter.step()
        rm.now, rm.opened = 2, True
        adapter.step()
        self.assertIsNone(adapter.progress.failed)

    def test_button_cycle_contact_and_final_score(self):
        labels = ['left_button', 'right_button']
        layout = {'Articulation': {'button': [{'label': x} for x in labels]}}
        adapter, rm = self.make('set_button_colors', layout,
            {'instruction': 'Set the left button to red and the right button to blue.'},
            {'start_colors': [0, 0], 'target_colors': [0, 1]})
        contact = {'left_button': True, 'right_button': True}
        adapter._contacts = lambda: contact
        adapter.step()
        self.assertEqual(adapter.score, 15)
        rm.now, rm.ratios['right_button'] = 0.1, 0.2
        adapter.step()
        self.assertEqual(adapter.button_colors[1], 0)
        rm.now, rm.ratios['right_button'] = 0.2, 1
        contact['right_button'] = False
        adapter.step()
        self.assertEqual(adapter.button_colors[1], 1)
        self.assertEqual(adapter.score, 30)
        rm.now, contact['right_button'] = 0.5, False
        adapter.step()
        self.assertEqual(adapter.reward, 0)
        self.assertEqual(adapter.score, 30)
        rm.now, contact['right_button'] = 0.6, True
        adapter.step()
        self.assertEqual(adapter.reward, 1)
        self.assertEqual(adapter.score, 100)
        self.assertEqual(len([x for x in rm.rows if x.get('subtask') == 'reward_final']), 1)
        adapter.test_visual.set_color.assert_any_call('right_button', 1)
        self.assertEqual(COLORS[1], (0.05, 0.15, 1.0))
        adapter.test_visual.publish_pending.assert_called()

    def test_pack_containment_rejects_protruding_and_under_floor_without_orientation_gate(self):
        from itertools import product
        from scipy.spatial.transform import Rotation
        adapter, rm = self.make('pack_mixed_objects_into_box_v1',
            {'Rigid': {'item': [{'label': x} for x in list('ABCD') + ['box']]}},
            {'instruction': '(A), (B), (C), (D)', 'task_order': list('ABCD')})
        position = np.array([0., 0., .04])
        orientation = np.array([1., 0., 0., 0.])
        small = np.array(list(product([-.01, .01], repeat=3)))
        box = np.array(list(product([-.1, .1], [-.1, .1], [0., .12])))
        floor = [[x, y, 0, 1, 0, 0, 0] for x, y in product([-.08, .08], repeat=2)]
        lm = SimpleNamespace(
            get_instance_name=lambda label, env_idx: label,
            get_instance_pose=lambda inst_name, env_idx: (np.zeros(3), [1, 0, 0, 0])
                if inst_name == 'box' else (position, orientation),
            get_instance_bbox_vertices=lambda inst_name, env_idx: box if inst_name == 'box' else small,
            get_instance_metadata=lambda **kwargs: {},
            get_functional_points=lambda **kwargs: floor)
        adapter.env.scene_manager = SimpleNamespace(layout_manager=lm)
        self.assertTrue(adapter._inside_box('A'))
        orientation[:] = Rotation.from_euler('xyz', [30, 70, 123], degrees=True).as_quat()[[3, 0, 1, 2]]
        self.assertTrue(adapter._inside_box('A'))
        position[0] = .079
        self.assertFalse(adapter._inside_box('A'))
        position[:] = [0, 0, -.03]
        self.assertFalse(adapter._inside_box('A'))

    def test_store_pliers_uses_alternative_alignment_and_prompt_order(self):
        order = ['wrench', 'pliers', 'hammer', 'tape_measure']
        adapter, _ = self.make('store_tools_in_toolbox',
            {'Rigid': {'tool': [{'label': x} for x in order]}},
            {'tool_order': order,
             'instruction': 'Place the wrench, pliers, hammer, and tape measure in order.'})
        self.assertEqual(adapter.contract['initial_target_objects'], ['wrench'])
        self.assertIsInstance(adapter.checks[1][0], list)
        self.assertEqual(len(adapter.checks[1][0]), 2)

    def test_fold_lower_first_is_bound_to_lower_geometry(self):
        adapter, _ = self.make('fold_clothes', {'Garment': {'cloth': [{'label': 'target'}]}},
            {'instruction': 'Fold the lower part, then the left sleeve, then the right sleeve.'})
        self.assertEqual(adapter.contract['stages'][0]['name'], 'lower part')
        self.assertEqual(adapter.checks[0][0][1]['point_A'], 'left_hem')


if __name__ == '__main__':
    unittest.main()
