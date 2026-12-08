"""Measured-data regressions for local IK continuity; never import ROS.

The source poses are deliberately kept unchanged, including the right-arm
orientation discrepancy at frame 25. A useful approximate solver must fit the
declared pose budgets without gratuitous wrist branch changes. The fixture is
evidence for this one path, not a general safety envelope or executable plan.
"""
import json
import math
from pathlib import Path
import unittest

import numpy as np
from scipy.spatial.transform import Rotation

from tools.agilex_eval_client.piper_ik import (
    PIPER_DEFAULT_LOWER, PIPER_DEFAULT_UPPER, PiperIK,
)


FIXTURE = Path(__file__).parent / 'fixtures' / 't2_id2_episode49_frames0_30.json'


def solver():
    return PiperIK(PIPER_DEFAULT_LOWER, PIPER_DEFAULT_UPPER)


class IKContinuityRegressionTests(unittest.TestCase):
    def assert_verified_pose(self, model, result, xyz, rotation):
        """Check actual FK/bounds, independently of optimizer success flags."""
        q = np.asarray(result.joints)
        self.assertTrue(np.isfinite(q).all())
        self.assertTrue(np.all(q >= np.asarray(PIPER_DEFAULT_LOWER)))
        self.assertTrue(np.all(q <= np.asarray(PIPER_DEFAULT_UPPER)))
        achieved_xyz, achieved_rotation = model.forward(q)
        position_error = float(np.linalg.norm(achieved_xyz - xyz))
        orientation_error = float((Rotation.from_matrix(achieved_rotation).inv()
                                   * Rotation.from_matrix(rotation)).magnitude())
        self.assertLessEqual(position_error, .005)
        self.assertLessEqual(orientation_error, math.radians(3))
        self.assertAlmostEqual(result.position_error_m, position_error, places=12)
        self.assertAlmostEqual(result.rotation_error_rad, orientation_error, places=12)
        self.assertEqual(model.max_position_error_m, .005)
        self.assertEqual(model.max_rotation_error_rad, math.radians(3))
        return position_error, orientation_error

    @unittest.skipUnless(FIXTURE.is_file(), "site trajectory fixture is excluded from source exports")
    def test_collected_eef_prefix_does_not_make_gratuitous_wrist_branch_changes(self):
        # Previous pose-first IK produced 31.78 / 99.28 degree right-wrist
        # changes at frames 24 / 25. Feasible local solutions under the SAME
        # 5 mm / 3 degree caps exist with < 5 degree adjacent changes.
        rows = json.loads(FIXTURE.read_text())['rows']
        model = solver()
        for arm, offset in [('left', 0), ('right', 7)]:
            seed = np.asarray(rows[0]['joint14'][offset:offset + 6])
            steps = []
            for row in rows:
                pose = np.asarray(row[arm + 'PoseXyzXyzw'])
                rotation = Rotation.from_quat(pose[3:]).as_matrix()
                result = model.solve(pose[:3], rotation, seed)
                self.assert_verified_pose(model, result, pose[:3], rotation)
                steps.append((math.degrees(float(np.max(np.abs(result.joints - seed)))), row['frame']))
                seed = np.asarray(result.joints)
            largest, frame = max(steps)
            self.assertLess(largest, 10., f'{arm} frame {frame}: {largest:.3f} degree branch jump')

    @unittest.skipUnless(FIXTURE.is_file(), "site trajectory fixture is excluded from source exports")
    def test_fk_derived_collected_prefix_tracks_continuously(self):
        # Positive control: FK-derived targets remove recorded EEF ambiguity.
        # Do not require exact original q near a singularity: it is the pose
        # tracking and continuity of the chosen solution that matter.
        rows = json.loads(FIXTURE.read_text())['rows']
        model = solver()
        for offset in (0, 7):
            seed = np.asarray(rows[0]['joint14'][offset:offset + 6])
            for row in rows:
                xyz, rotation = model.forward(row['joint14'][offset:offset + 6])
                result = model.solve(xyz, rotation, seed)
                position, orientation = self.assert_verified_pose(model, result, xyz, rotation)
                self.assertLess(position, .0005)
                self.assertLess(orientation, math.radians(.5))
                self.assertLess(np.max(np.abs(result.joints - seed)), math.radians(10))
                seed = np.asarray(result.joints)

    def test_repeated_subcap_target_progresses_instead_of_sticking_in_dead_zone(self):
        # A nearest-feasible-only objective returns seed unchanged because
        # this target is already inside 5 mm / 3 degrees. Pose cost must still
        # drive a real correction and converge on repeated observations.
        model = solver()
        seed = np.array([.2, .7, -.8, -.1, .4, .2])
        xyz, rotation = model.forward(seed)
        target_xyz = xyz + np.array([.001, 0., 0.])
        target_rotation = rotation @ Rotation.from_rotvec([0., 0., .005]).as_matrix()
        first = model.solve(target_xyz, target_rotation, seed)
        first_position, first_orientation = self.assert_verified_pose(
            model, first, target_xyz, target_rotation)
        self.assertLess(first_position, .00095, 'small translation must produce progress')
        self.assertLess(first_orientation, .00475, 'small rotation must produce progress')
        seed = np.asarray(first.joints)
        for _ in range(11):
            result = model.solve(target_xyz, target_rotation, seed)
            position, orientation = self.assert_verified_pose(model, result, target_xyz, target_rotation)
            seed = np.asarray(result.joints)
        self.assertLess(position, .00005)
        self.assertLess(orientation, .001)

    def test_well_conditioned_smooth_path_retains_tracking_accuracy(self):
        model = solver()
        origin = np.array([.2, .7, -.8, -.1, .4, .2])
        seed = origin.copy()
        for step in range(1, 17):
            desired = origin + step * np.array([.001, .002, -.002, .001, .001, -.001])
            xyz, rotation = model.forward(desired)
            result = model.solve(xyz, rotation, seed)
            position, orientation = self.assert_verified_pose(model, result, xyz, rotation)
            self.assertLess(position, .0002)
            self.assertLess(orientation, math.radians(.1))
            self.assertLess(np.max(np.abs(result.joints - seed)), math.radians(.5))
            seed = np.asarray(result.joints)


if __name__ == '__main__':
    unittest.main()
