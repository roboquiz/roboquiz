"""Independent recorded-pose checks for the XVLA/Piper boundary (no ROS)."""
import json
from pathlib import Path
import unittest

import numpy as np
from scipy.spatial.transform import Rotation

from .adapter import native_to_wire_actions, wire_to_native_state, TRAINING_WIDTH_M
from tools.agilex_eval_client.client import eef20_to_poscmd
from tools.agilex_eval_client.replay import recorded_eef20


class RecordedContractTests(unittest.TestCase):
    def test_collected_episode49_quaternions_match_xvla_training_layout(self):
        fixture = Path(__file__).parents[1] / 'agilex_eval_client/tests/fixtures/t2_id2_episode49_frames0_30.json'
        rows = json.loads(fixture.read_text())['rows']
        for row in rows:
            expected = []
            for side, grip_index in (('left', 6), ('right', 13)):
                pose = np.asarray(row[side + 'PoseXyzXyzw'], dtype=np.float32)
                # The actual training helper uses normalized xyzw, followed
                # by as_matrix()[..., :, :2].reshape(..., 6), not column concat.
                quat = pose[3:] / np.linalg.norm(pose[3:])
                matrix = Rotation.from_quat(quat).as_matrix()
                expected.extend(pose[:3])
                expected.extend(matrix[:, :2].reshape(6))
                expected.append(1 - row['joint14'][grip_index] / .08)
            converted = wire_to_native_state(recorded_eef20(row))
            np.testing.assert_allclose(converted, expected, atol=2e-7, rtol=0)

    def test_native_closed_scores_reach_physical_gripper_width_once(self):
        row = np.zeros(20)
        # Native interleaved first two identity columns.
        row[3:9] = row[13:19] = [1, 0, 0, 1, 0, 0]
        for closed_score, expected_width in ((0, .08), (.5, .04), (1, 0)):
            row[[9, 19]] = closed_score
            converted = native_to_wire_actions(row[None])[0]
            left, right = eef20_to_poscmd(converted)
            self.assertAlmostEqual(left.gripper, expected_width)
            self.assertAlmostEqual(right.gripper, expected_width)
        self.assertEqual(TRAINING_WIDTH_M, .08)


if __name__ == '__main__':
    unittest.main()
