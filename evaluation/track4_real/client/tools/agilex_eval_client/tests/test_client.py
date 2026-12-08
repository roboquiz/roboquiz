import unittest
from types import SimpleNamespace
from unittest.mock import Mock, patch

import numpy as np

from tools.agilex_eval_client.client import (
    ActionContractError,
    action_to_commands,
    check_server_contract,
    eef20_to_poscmd,
    validate_action,
    RosActionPublisher,
)


class DualClientContractTests(unittest.TestCase):
    def test_publish_rate_is_shared_across_interfaces(self):
        publisher = RosActionPublisher.__new__(RosActionPublisher)
        publisher._publish_period = 0.1
        publisher._last_published = None
        publisher._require_subscribers = Mock()
        publisher.check_health = Mock()
        publisher._JointState = publisher._RosPosCmd = SimpleNamespace
        for name in ('_joint_left', '_joint_right', '_eef_left', '_eef_right'):
            setattr(publisher, name, Mock())
        eef = [0.1, 0.0, 0.2, 1, 0, 0, 0, 1, 0, 0.5] * 2
        clock = [1.0]
        def advance(seconds):
            clock[0] += seconds
        with patch('tools.agilex_eval_client.client.time.monotonic', side_effect=lambda: clock[0]), \
             patch('tools.agilex_eval_client.client.time.sleep', side_effect=advance) as sleep:
            publisher.publish(eef, 'eef')
            clock[0] += 0.025
            publisher.publish([0.0] * 14, 'joint')
        self.assertAlmostEqual(sum(call.args[0] for call in sleep.call_args_list), 0.075)
        self.assertTrue(all(call.args[0] <= .05 for call in sleep.call_args_list))
        for name in ('_joint_left', '_joint_right', '_eef_left', '_eef_right'):
            getattr(publisher, name).publish.assert_called_once()

    def test_invalid_publish_rate_rejected_before_ros_initialization(self):
        for value in (0, -1, float('nan'), float('inf')):
            with self.subTest(value=value), self.assertRaises(ValueError):
                RosActionPublisher(control_frequency_hz=value)

    def test_ping_resolves_eef_and_joint(self):
        self.assertEqual(check_server_contract({"type": "pong", "representation": "eef"}), "eef")
        self.assertEqual(check_server_contract({"type": "pong", "representation": "joint"}), "joint")
        self.assertEqual(
            check_server_contract({"type": "pong", "representation": "eef", "action_dim": 20}), "eef"
        )

    def test_auto_fails_when_server_does_not_advertise_supported_mode(self):
        with self.assertRaises(ActionContractError):
            check_server_contract({"type": "pong"}, "auto")
        with self.assertRaises(ActionContractError):
            check_server_contract({"type": "pong", "representation": "eef"}, "joint")

    def test_exact_dimensions_are_required(self):
        np.testing.assert_equal(validate_action(np.zeros(14), "joint").shape, (14,))
        np.testing.assert_equal(validate_action(np.zeros(20), "eef").shape, (20,))
        with self.assertRaises(ActionContractError):
            validate_action(np.zeros(14), "eef")
        with self.assertRaises(ActionContractError):
            validate_action(np.zeros(20), "joint")

    def test_identity_eef_rot6d_maps_to_zero_euler_and_gripper_width(self):
        # first two columns of identity, repeated for both arms
        identity_rot6d = [1.0, 0.0, 0.0, 0.0, 1.0, 0.0]
        action = [0.1, 0.2, 0.3, *identity_rot6d, 0.5, -0.1, 0.0, 0.4, *identity_rot6d, 1.0]
        left, right = eef20_to_poscmd(action)
        self.assertAlmostEqual(left.roll, 0.0, places=7)
        self.assertAlmostEqual(left.pitch, 0.0, places=7)
        self.assertAlmostEqual(left.yaw, 0.0, places=7)
        self.assertAlmostEqual(left.gripper, 0.04, places=7)
        self.assertAlmostEqual(right.gripper, 0.08, places=7)

    def test_serializable_joint_and_eef_commands(self):
        self.assertEqual(action_to_commands(np.zeros(14), "joint")["interface"], "joint")
        self.assertEqual(action_to_commands(np.zeros(20), "eef")["interface"], "eef")


if __name__ == "__main__":
    unittest.main()
