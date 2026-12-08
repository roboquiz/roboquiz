import unittest
from unittest.mock import patch
from .efficiency import trajectory, efficiency_metrics


class EfficiencyTests(unittest.TestCase):
    def states(self):
        return [dict(sim_time_s=i*.04, arms={a: {'ee_pose': [i*.1, 0, 0, 1, 0, 0, 0]}
                    for a in ('left_arm', 'right_arm')}) for i in range(3)]

    def test_dual_arm_length_and_time(self):
        r=trajectory([0,.04,.08], [[[0,0,0],[0,0,0]],[[1,0,0],[0,2,0]],[[1,0,0],[0,3,0]]])
        self.assertEqual(r['path_length_m'],4)
        self.assertEqual(r['duration_s'],.08)

    def test_failure_does_not_read_reference(self):
        with patch(f'{__package__}.efficiency.load_reference') as load:
            r=efficiency_metrics([],[],{},False)
            self.assertIsNone(r['path_efficiency']);load.assert_not_called()

    def test_formula_and_cap(self):
        with patch(f'{__package__}.efficiency.load_reference',return_value={'path_length_m':.2,'duration_s':.16}):
            r=efficiency_metrics(self.states(),[],{},True)
            self.assertEqual(r['path_efficiency'],.5)
            self.assertEqual(r['time_efficiency'],1)

    def test_gaps_are_not_silently_short_paths(self):
        with self.assertRaises(ValueError):trajectory([0,1], [[[0,0,0]]*2]*2)

    def test_final_event_truncates(self):
        with patch(f'{__package__}.efficiency.load_reference',return_value={'path_length_m':.2,'duration_s':.04}):
            r=efficiency_metrics(self.states(),[dict(subtask='reward_final',event='completed',sim_time_s=.04)],{},True)
            self.assertEqual(r['path_efficiency'],1)
            self.assertEqual(r['time_to_success_s'],.04)

    def test_missing_reference(self):
        with patch(f'{__package__}.efficiency.load_reference',side_effect=ValueError('ambiguous')):
            r=efficiency_metrics(self.states(),[],{},True)
            self.assertFalse(r['available']); self.assertIsNone(r['time_efficiency'])


if __name__ == '__main__': unittest.main()
