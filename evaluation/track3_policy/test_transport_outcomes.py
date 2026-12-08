import unittest
from Metrics.compute_metrics import transport_metrics, grasp_stability_metrics


class TransportOutcomesTests(unittest.TestCase):
    def test_all_observed_outcomes_count_without_motion_or_pose(self):
        actions = []
        for i, outcome in enumerate(('release', 'drop', None), 1):
            base = dict(kind='action', arm='left_arm', object='bowl', operation_id=i, event='occurred')
            actions.append(dict(base, action='grasp', confirmed_time_s=i * 2))
            if outcome:
                actions.append(dict(base, action=outcome, confirmed_time_s=i * 2 + 1))
        result = transport_metrics(actions, [], {})
        self.assertEqual(result['stability'], 0.5)
        self.assertEqual(result['transport_attempt_count'], 3)
        self.assertEqual(result['censored_transport_count'], 1)
        self.assertNotIn('transport_threshold_m', result)
        self.assertNotIn('post_grasp_outcome_stability', grasp_stability_metrics(actions))

    def test_no_outcomes_is_unknown(self):
        self.assertIsNone(transport_metrics([])['stability'])


if __name__ == '__main__':
    unittest.main()
