import json
import math
import unittest

import numpy as np

from tools.agilex_eval_client.ee_tracking_metrics import analyze_tracking


def rotations(count, angle=0.):
    c, s = math.cos(angle), math.sin(angle)
    return np.repeat(np.array([[[c, -s, 0], [s, c, 0], [0, 0, 1.]]]), count, axis=0)


class EETrackingMetricsTests(unittest.TestCase):
    def call(self, t, p, mt, mp, **kwargs):
        return analyze_tracking(t, p, rotations(len(t)), mt, mp, rotations(len(mt)),
                                target_kind='command_fk', **kwargs)

    def test_known_errors_units_segments_and_threshold_denominators(self):
        t = np.arange(4.)
        measured = np.array([[.001, 0, 0], [0, .003, 0], [0, 0, .006], [.011, 0, 0]])
        result = analyze_tracking(t, np.zeros((4, 3)), rotations(4), t, measured,
                                  rotations(4, math.radians(2)), target_kind='original_model_target',
                                  segments=['hold', 'hold', 'move', 'move'], diagnostic_lag_ms=None)
        overall = result['overall']
        self.assertAlmostEqual(overall['position_mm']['mean'], 5.25)
        self.assertAlmostEqual(overall['rotation_deg']['mean'], 2.)
        self.assertEqual(overall['position_exceeds_mm']['5'], {'count': 2, 'denominator': 4, 'fraction': .5})
        self.assertEqual(result['by_segment']['hold']['position_mm']['mean'], 2.)
        self.assertFalse(result['method']['command_fk_is_measured'])
        self.assertEqual(result['target_kind'], 'original_model_target')

    def test_missing_feedback_is_na_and_never_zero(self):
        r = self.call([0., 1.], np.zeros((2, 3)), [], [], diagnostic_lag_ms=None)
        self.assertIsNone(r['overall']['position_mm']['mean'])
        self.assertIsNone(r['overall']['position_exceeds_mm']['5']['fraction'])
        self.assertEqual(r['overall']['unmatched_count'], 2)
        self.assertIsNone(r['samples'][0]['position_error_mm'])
        json.dumps(r, allow_nan=False)

    def test_nearest_match_gap_limit_and_no_extrapolation(self):
        r = self.call([-.001, .005, .06, .201], np.zeros((4, 3)),
                      [0., .01, .1, .2], np.zeros((4, 3)), diagnostic_lag_ms=None)
        self.assertEqual([s['matched'] for s in r['samples']], [False, True, False, False])
        self.assertEqual(r['samples'][1]['measured_index'], 0)  # Tie: earlier.
        self.assertEqual(r['samples'][2]['na_reason'], 'feedback_gap_exceeded')
        self.assertEqual(r['samples'][3]['na_reason'], 'outside_measured_time_span')

    def test_invalid_nearest_pose_is_not_replaced_with_neighbor(self):
        p = np.zeros((3, 3)); p[1, 0] = np.nan
        r = self.call([.01], [[0, 0, 0]], [0., .01, .02], p, diagnostic_lag_ms=None)
        self.assertEqual(r['overall']['matched_count'], 0)
        self.assertEqual(r['samples'][0]['na_reason'], 'invalid_measured_pose')
        self.assertEqual(r['inputs']['invalid_measured_count'], 1)
        json.dumps(r, allow_nan=False)

    def test_known_sixty_ms_delay_does_not_replace_primary_errors(self):
        t = np.arange(0., 1.001, .01)
        p = np.column_stack((.1 * t, np.zeros_like(t), np.zeros_like(t)))
        # The same trajectory is observed 60 ms after target publication.
        r = self.call(t, p, t + .06, p)
        self.assertAlmostEqual(r['overall']['position_mm']['mean'], 6., places=8)
        self.assertEqual(r['diagnostic_lag']['best_lag_ms'], 60.)
        self.assertEqual(r['method']['primary_time_shift_ms'], 0)
        self.assertEqual(len(set(row['common_target_count'] for row in r['diagnostic_lag']['sweep'])), 1)
        self.assertGreater(r['overall']['unmatched_count'], 0)
        self.assertAlmostEqual(r['diagnostic_lag']['sweep'][6]['position_mm']['max'], 0.)

    def test_hold_alone_does_not_identify_a_delay(self):
        t = np.arange(0., 1.001, .01)
        r = self.call(t, np.zeros((len(t), 3)), t, np.zeros((len(t), 3)))
        self.assertIsNone(r['diagnostic_lag']['best_lag_ms'])
        self.assertEqual(r['diagnostic_lag']['na_reason'], 'no_dynamic_position_excitation')

    def test_rotation_wrap_is_geodesic_and_invalid_reflection_unavailable(self):
        t = [0., 1.]
        mr = rotations(2, math.radians(-179)); mr[1] = np.diag([-1., 1., 1.])
        r = analyze_tracking(t, np.zeros((2, 3)), rotations(2, math.radians(179)),
                             t, np.zeros((2, 3)), mr, target_kind='ik_target', diagnostic_lag_ms=None)
        self.assertAlmostEqual(r['overall']['rotation_deg']['mean'], 2.)
        self.assertEqual(r['overall']['matched_count'], 1)

    def test_unsorted_feedback_and_duplicates_retain_original_index(self):
        r = self.call([0., 1.], np.zeros((2, 3)), [1., 0., 0.],
                      [[.002, 0, 0], [.001, 0, 0], [999., 0, 0]], diagnostic_lag_ms=None)
        self.assertEqual([s['measured_index'] for s in r['samples']], [1, 0])
        self.assertEqual(r['inputs']['duplicate_measured_time_count'], 1)
        self.assertAlmostEqual(r['overall']['position_mm']['mean'], 1.5)

    def test_empty_targets_produce_empty_coverage(self):
        r = self.call([], [], [], [])
        self.assertEqual(r['overall']['target_count'], 0)
        self.assertIsNone(r['overall']['coverage_fraction'])
        self.assertIsNone(r['diagnostic_lag']['best_lag_ms'])
        json.dumps(r, allow_nan=False)

    def test_structural_errors_are_rejected(self):
        args = ([0.], [[0, 0, 0]], rotations(1), [0.], [[0, 0, 0]], rotations(1))
        with self.assertRaises(ValueError): analyze_tracking(*args, target_kind='measured_fk')
        for kwargs in ({'segments': []}, {'max_match_gap_s': 0}, {'max_match_gap_s': True},
                       {'diagnostic_lag_ms': [-1]}, {'diagnostic_lag_ms': [float('nan')]}):
            with self.subTest(kwargs=kwargs), self.assertRaises(ValueError):
                analyze_tracking(*args, target_kind='command_fk', **kwargs)


if __name__ == '__main__':
    unittest.main()
