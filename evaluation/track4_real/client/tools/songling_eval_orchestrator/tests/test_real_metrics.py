import tempfile
import unittest
from pathlib import Path

import numpy as np

from tools.songling_eval_orchestrator.real_metrics import (
    RULE_REVISION,
    compute_arm_kinematics,
    compute_episode_kinematics,
    compute_real_metrics,
)


class RealMetricsTest(unittest.TestCase):
    def test_arm_metrics_use_observed_positions_and_keep_units(self):
        positions = np.cumsum(np.array([[0.0, 0.0, 0.0]] + [
            [0.001 * (1 + (index % 4)), 0.0, 0.0] for index in range(20)
        ]), axis=0)
        samples = [(index * 0.01, point) for index, point in enumerate(positions)]
        result = compute_arm_kinematics(samples, source_file="raw/episode.mcap")
        self.assertAlmostEqual(result["path_length_m"]["value"], 0.05)
        self.assertAlmostEqual(result["end_displacement_m"]["value"], 0.05)
        self.assertEqual(result["path_length_m"]["unit"], "m")
        self.assertEqual(result["time_source"], "ros_publish_time_ns")
        self.assertIn("value", result["sparc"])

    def test_time_gap_excludes_path_segment_and_marks_sparc_na(self):
        samples = [(0.0, (0.0, 0.0, 0.0)), (0.01, (0.1, 0.0, 0.0)),
                   (0.25, (0.2, 0.0, 0.0)), (0.26, (0.3, 0.0, 0.0)),
                   (0.27, (0.31, 0.0, 0.0)), (0.28, (0.34, 0.0, 0.0))]
        result = compute_arm_kinematics(samples)
        self.assertAlmostEqual(result["path_length_m"]["value"], 0.24)
        self.assertEqual(result["gap_count"], 1)
        self.assertIsNone(result["sparc"]["value"])
        self.assertEqual(result["sparc"]["na_reason"], "time_gap_gt_0.10s")

    def test_episode_requires_both_arms_for_sum_but_reports_available_arm_means(self):
        result = compute_episode_kinematics({
            "left": [(0.0, (0.0, 0.0, 0.0)), (0.01, (0.01, 0.0, 0.0))],
            "right": [],
        })
        self.assertIsNone(result["both_arms"]["path_length_sum_m"]["value"])
        self.assertAlmostEqual(result["both_arms"]["end_displacement_mean_m"]["value"], 0.01)

    def test_package_without_mcap_is_explicitly_na(self):
        with tempfile.TemporaryDirectory() as folder:
            result = compute_real_metrics(Path(folder))
        self.assertEqual(result["rule_revision"], RULE_REVISION)
        self.assertIsNone(result["aggregate"]["path_length_m"]["value"])
        self.assertEqual(result["aggregate"]["path_length_m"]["na_reason"], "missing_pose_mcap")
        # Reference-trajectory metrics are intentionally omitted for real robot
        # packages; there is no same-layout human/reference trace to compare.
        self.assertNotIn("path_efficiency", result["metrics"])
        self.assertNotIn("time_efficiency", result["metrics"])


if __name__ == "__main__":
    unittest.main()
