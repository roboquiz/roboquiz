import ast
import os
from pathlib import Path
import threading
import unittest
from types import SimpleNamespace

from tools.songling_eval_orchestrator.piper_driver_runtime import (
    PiperFrameHealth, install_receive_monitor, measured_gripper_metres,
    feedback_unavailable_reason,
)


DRIVER = Path(os.environ.get(
    "PIPER_DRIVER_TEST_SOURCE",
    Path.home() / "cobot_magic/Piper_ros_private-ros-noetic/src/piper/scripts/piper_start_ms_node.py",
))
CAN_SOURCE = Path(os.environ.get(
    "PIPER_CAN_TEST_SOURCE",
    Path.home() / "miniconda3/envs/aloha/lib/python3.8/site-packages/piper_sdk/hardware_port/can_encapsulation_v0_4_0.py",
))

for variable, source in (("PIPER_DRIVER_TEST_SOURCE", DRIVER), ("PIPER_CAN_TEST_SOURCE", CAN_SOURCE)):
    if variable in os.environ and not source.is_file():
        raise FileNotFoundError(f"{variable} does not name a file: {source}")



class Clock:
    def __init__(self):
        self.now = 10.0

    def monotonic(self):
        return self.now

    def time(self):
        return 1000.0 + self.now


class Fixture:
    def __init__(self, require_position_mode_reset=False):
        self.clock = Clock()
        self.monitor = PiperFrameHealth('can_left', clock=self.clock.monotonic, wall=self.clock.time,
                                        require_position_mode_reset=require_position_mode_reset)

    def frame(self, can_id, data, **changes):
        values = dict(arbitration_id=can_id, dlc=8, data=bytes(data), timestamp=self.clock.time(),
                      is_extended_id=False, is_remote_frame=False, is_error_frame=False, is_fd=False)
        values.update(changes)
        return SimpleNamespace(**values)

    def motor(self, index, status=0x40, **changes):
        self.monitor.observe(self.frame(0x260 + index, [0, 230, 0, 30, 25, status, 0, 0], **changes))

    def ready(self, status=0x40):
        for index in range(1, 7):
            self.motor(index, status)
        self.monitor.observe(self.frame(0x2A1, [1, 0, 1, 2, 0, 0, 0, 0]))
        for can_id in (0x2A5, 0x2A6, 0x2A7):
            self.monitor.observe(self.frame(can_id, (100).to_bytes(4, 'big', signed=True)
                                           + (-200).to_bytes(4, 'big', signed=True)))
        self.monitor.observe(self.frame(0x2A8, (900).to_bytes(4, 'big', signed=True) + bytes([0, 0, 0x40, 0])))


def extract_class(path, class_name, methods, globals_dict):
    """Compile only chosen method definitions; never import the real driver/SDK."""
    tree = ast.parse(path.read_text())
    source_class = next(node for node in tree.body if isinstance(node, ast.ClassDef) and node.name == class_name)
    source_class.decorator_list = []
    source_class.bases = []
    source_class.body = [node for node in source_class.body if isinstance(node, ast.FunctionDef) and node.name in methods]
    selected = ast.Module(body=[source_class], type_ignores=[])
    ast.fix_missing_locations(selected)
    exec(compile(selected, str(path), 'exec'), globals_dict)
    return globals_dict[class_name]


class RuntimeHealthTests(unittest.TestCase):
    def test_measured_closed_offset_has_explicit_boundary_and_never_changes_raw_frame(self):
        for raw in (-300, -1000):
            with self.subTest(raw=raw):
                f = Fixture()
                f.ready()
                payload = raw.to_bytes(4, 'big', signed=True) + bytes([0, 0, 0x40, 0])
                f.monitor.observe(f.frame(0x2A8, payload))
                health = f.monitor.snapshot(True)
                grip = health['gripper']
                self.assertTrue(health['feedbackReady'])
                self.assertFalse(grip['withinCommandRange'])
                self.assertTrue(grip['withinFeedbackRange'])
                self.assertEqual(grip['raw'], raw)
                self.assertEqual(grip['rawHex'], payload.hex())
                self.assertEqual(grip['metres'], raw / 1e6)
                self.assertEqual(grip['controlMetres'], 0.)
                self.assertEqual(grip['zeroCorrectionMetres'], -raw / 1e6)
                ack = f.monitor.enable_verified(True)
                self.assertEqual(ack['code'], 'already_enabled')
                self.assertTrue(ack['success'])
                self.assertFalse(ack['commandsSent'])

    def test_feedback_outside_small_closed_offset_keeps_specific_error(self):
        for raw in (-1001, -7200, 80001):
            with self.subTest(raw=raw):
                f = Fixture()
                f.ready()
                f.monitor.observe(f.frame(0x2A8, raw.to_bytes(4, 'big', signed=True) + bytes([0, 0, 0x40, 0])))
                health = f.monitor.snapshot(True)
                self.assertFalse(health['feedbackReady'])
                self.assertEqual(health['gripper']['raw'], raw)
                self.assertIsNone(health['gripper']['controlMetres'])
                reason = feedback_unavailable_reason(health)
                self.assertIn('outside accepted range', reason)
                self.assertIn(f'actual={raw / 1e6!r}', reason)
                self.assertNotIn('stale', reason)
                self.assertFalse(f.monitor.enable_verified(True)['success'])

    def test_corrected_gripper_does_not_override_fault_stale_or_disabled_motor(self):
        for problem in ('fault', 'stale', 'disabled'):
            with self.subTest(problem=problem):
                f = Fixture()
                f.ready()
                f.monitor.observe(f.frame(0x2A8, (-300).to_bytes(4, 'big', signed=True) + bytes([0, 0, 0x40, 0])))
                if problem == 'fault':
                    f.motor(2, 0x60)
                elif problem == 'disabled':
                    f.motor(2, 0)
                else:
                    f.clock.now += .6
                result = f.monitor.enable_verified(True)
                self.assertFalse(result['success'])
                self.assertFalse(result['commandsSent'])

    def test_measured_gripper_helper_rejects_nonfinite_and_upper_overflow(self):
        for value in (float('nan'), float('inf'), float('-inf'), -.001001, -.0072, .080001, True, None):
            with self.subTest(value=value), self.assertRaises(ValueError):
                measured_gripper_metres(value)
        for value, expected in [(-.001, 0.), (-.0003, 0.), (0., 0.), (.08, .08)]:
            self.assertEqual(measured_gripper_metres(value), expected)

    def test_empty_and_complete_health_distinguish_unknown_from_disabled(self):
        f = Fixture()
        missing = f.monitor.snapshot()
        self.assertFalse(missing['available'])
        self.assertIsNone(missing['motors'][0]['enabled'])
        f.ready()
        health = f.monitor.snapshot(True)
        self.assertTrue(health['feedbackReady'])
        self.assertTrue(health['allMotorsEnabled'])
        self.assertEqual(health['joints']['raw'], [100, -200] * 3)
        self.assertEqual(health['gripper']['metres'], .0009)
        f.motor(2, 0)
        health = f.monitor.snapshot(True)
        self.assertTrue(health['allMotorFeedbackFresh'])
        self.assertFalse(health['allMotorsEnabled'])
        self.assertIs(health['motors'][1]['enabled'], False)

    def test_one_stale_motor_cannot_be_hidden_by_other_new_frames(self):
        f = Fixture()
        f.ready()
        f.clock.now += .6
        for index in range(2, 7):
            f.motor(index)
        health = f.monitor.snapshot(True)
        self.assertFalse(health['motors'][0]['fresh'])
        self.assertTrue(health['motors'][1]['fresh'])
        self.assertFalse(health['allMotorsEnabled'])

    def test_kernel_timestamp_rejects_buffered_or_unstamped_frames(self):
        f = Fixture()
        f.ready()
        f.motor(1, timestamp=f.clock.time() - 3)
        health = f.monitor.snapshot()
        self.assertEqual(health['motors'][0]['ageSec'], 0)
        self.assertFalse(health['motors'][0]['fresh'])
        f.motor(1, timestamp=0)
        self.assertFalse(f.monitor.snapshot()['allMotorFeedbackFresh'])

    def test_malformed_frame_invalidates_that_id_without_becoming_zero(self):
        f = Fixture()
        f.ready()
        for change in ({'dlc': 4}, {'is_remote_frame': True}, {'is_error_frame': True}, {'is_extended_id': True}):
            f.motor(1, **change)
            health = f.monitor.snapshot()
            self.assertFalse(health['motors'][0]['seen'])
            self.assertIsNone(health['motors'][0]['enabled'])
            f.motor(1)
        self.assertEqual(f.monitor.snapshot()['invalidFrameCount'], 4)

    def test_negative_gripper_preserved_and_never_reported_ready(self):
        f = Fixture()
        f.ready()
        f.monitor.observe(f.frame(0x2A8, (-7200).to_bytes(4, 'big', signed=True) + bytes([0, 0, 0x40, 0])))
        health = f.monitor.snapshot()
        self.assertEqual(health['gripper']['raw'], -7200)
        self.assertEqual(health['gripper']['metres'], -.0072)
        self.assertFalse(health['feedbackReady'])
        self.assertFalse(f.monitor.enable_verified()['success'])

    def test_enabled_with_fault_does_not_pass_verification(self):
        f = Fixture()
        f.ready()
        f.motor(6, 0x60)
        health = f.monitor.snapshot()
        self.assertTrue(health['allMotorsEnabled'])
        self.assertEqual(health['motorFaults'], ['motor_6:driver_error'])
        self.assertFalse(f.monitor.enable_verified()['success'])

    def test_enable_service_only_acknowledges_already_enabled_without_commands(self):
        f = Fixture()
        f.ready(0)
        result = f.monitor.enable_verified()
        self.assertEqual(result['code'], 'enable_sequence_unverified')
        self.assertFalse(result['commandsSent'])
        f.ready()
        result = f.monitor.enable_verified()
        self.assertEqual(result['code'], 'already_enabled')
        self.assertTrue(result['success'])
        self.assertFalse(result['commandsSent'])

    @unittest.skipUnless(CAN_SOURCE.is_file(), "requires the deployed Piper SDK source")
    def test_real_sdk_read_method_uses_installed_wrapper_and_original_callback(self):
        f = Fixture()
        parsed = []
        cls = extract_class(CAN_SOURCE, 'C_STD_CAN', {'ReadCanMessage'}, {})
        port = cls()
        status = SimpleNamespace(BUS_STATE_ACTIVE=1, READ_CAN_MSG_TIMEOUT=2,
                                 READ_CAN_MSG_OK=3, READ_CAN_MSG_FAILED=4)
        port.CAN_STATUS = status
        port.is_can_bus_ok = lambda: status.BUS_STATE_ACTIVE
        message = f.frame(0x261, [0, 230, 0, 30, 25, 0x40, 0, 0])
        port.bus = SimpleNamespace(recv=lambda timeout: message)
        port.callback_function = parsed.append
        fake_sdk = SimpleNamespace(GetCanBus=lambda: port)
        install_receive_monitor(fake_sdk, f.monitor)
        self.assertEqual(port.ReadCanMessage(), status.READ_CAN_MSG_OK)
        self.assertEqual(parsed, [message])
        self.assertTrue(f.monitor.snapshot()['motors'][0]['fresh'])
        self.assertTrue(f.monitor.snapshot()['motors'][0]['enabled'])


class PositionModeRecoveryTests(unittest.TestCase):
    RESET = bytes([0x02, 0, 0, 0, 0, 0, 0, 0])
    POSITION_MODE = bytes([0x01, 0x01, 20, 0x00, 0, 0, 0, 0])
    MIT_MODE = bytes([0x01, 0x01, 20, 0xAD, 0, 0, 0, 0])

    def test_opt_in_starts_unknown_and_refuses_even_healthy_enabled_feedback(self):
        f = Fixture(require_position_mode_reset=True)
        f.ready()
        result = f.monitor.enable_verified(True)
        self.assertFalse(result['success'])
        self.assertFalse(result['commandsSent'])
        self.assertEqual(result['code'], 'position_mode_recovery_required')
        health = result['health']
        self.assertTrue(health['positionModeRecoveryRequired'])
        self.assertEqual(health['positionModeRecoveryReason'], 'reset_not_observed_since_monitor_start')
        self.assertIsNone(health['lastModeResetAt'])
        self.assertIsNone(health['lastModeResetMonotonic'])
        self.assertIsNone(health['lastMITAt'])
        self.assertTrue(health['positionModeRecoveryObservationOnly'])
        self.assertFalse(health['positionModeHardwareVerified'])

    def test_default_remains_compatible_without_claiming_a_reset_was_seen(self):
        f = Fixture()
        f.ready()
        health = f.monitor.snapshot()
        self.assertFalse(health['requirePositionModeReset'])
        self.assertFalse(health['positionModeRecoveryRequired'])
        self.assertIsNone(health['lastModeResetAt'])
        self.assertFalse(health['positionModeHardwareVerified'])
        self.assertTrue(f.monitor.enable_verified()['success'])

    def test_only_observed_fresh_reset_clears_prerequisite_and_records_both_clocks(self):
        f = Fixture(require_position_mode_reset=True)
        f.ready()
        f.monitor.observe(f.frame(0x151, self.POSITION_MODE))
        f.monitor.observe(f.frame(0x150, bytes([1, 0, 0, 0, 0, 0, 0, 0])))
        self.assertTrue(f.monitor.snapshot()['positionModeRecoveryRequired'])
        f.clock.now += .01
        f.monitor.observe(f.frame(0x150, self.RESET))
        health = f.monitor.snapshot()
        self.assertFalse(health['positionModeRecoveryRequired'])
        self.assertEqual(health['positionModeRecoveryReason'], 'mode_reset_command_observed')
        self.assertEqual(health['lastModeResetAt'], f.clock.time())
        self.assertEqual(health['lastModeResetMonotonic'], f.clock.monotonic())
        self.assertEqual(health['lastModeResetCanTimestamp'], f.clock.time())
        self.assertFalse(health['positionModeHardwareVerified'])
        result = f.monitor.enable_verified()
        self.assertTrue(result['success'])
        self.assertFalse(result['commandsSent'])

    def test_each_mit_command_rearms_guard_and_position_command_cannot_clear_it(self):
        f = Fixture(require_position_mode_reset=True)
        f.ready()
        f.monitor.observe(f.frame(0x150, self.RESET))
        reset_at = f.clock.time()
        for _ in range(2):
            f.clock.now += .01
            f.monitor.observe(f.frame(0x151, self.MIT_MODE))
            health = f.monitor.snapshot()
            self.assertTrue(health['positionModeRecoveryRequired'])
            self.assertEqual(health['positionModeRecoveryReason'], 'mit_mode_command_observed')
            self.assertEqual(health['lastMITAt'], f.clock.time())
            self.assertEqual(health['lastModeResetAt'], reset_at)
            f.monitor.observe(f.frame(0x151, self.POSITION_MODE))
            self.assertTrue(f.monitor.snapshot()['positionModeRecoveryRequired'])
            f.clock.now += .01
            f.monitor.observe(f.frame(0x150, self.RESET))
            self.assertFalse(f.monitor.snapshot()['positionModeRecoveryRequired'])
            reset_at = f.clock.time()

    def test_malformed_or_stale_reset_observation_never_clears_guard(self):
        changes = [{'dlc': 4}, {'data': bytes(7)}, {'is_remote_frame': True},
                   {'is_error_frame': True}, {'is_extended_id': True}, {'is_fd': True},
                   {'timestamp': None}, {'timestamp': 0}, {'timestamp': float('nan')},
                   {'timestamp': 1000.0}, {'timestamp': 1011.0}]
        for change in changes:
            with self.subTest(change=change):
                f = Fixture(require_position_mode_reset=True)
                f.ready()
                arguments = dict(change)
                data = arguments.pop('data', self.RESET)
                f.monitor.observe(f.frame(0x150, data, **arguments))
                health = f.monitor.snapshot()
                self.assertTrue(health['positionModeRecoveryRequired'])
                self.assertIsNone(health['lastModeResetAt'])
                self.assertFalse(f.monitor.enable_verified()['commandsSent'])

    def test_malformed_mode_command_after_reset_invalidates_the_prerequisite(self):
        f = Fixture(require_position_mode_reset=True)
        f.ready()
        f.monitor.observe(f.frame(0x150, self.RESET))
        f.monitor.observe(f.frame(0x151, self.POSITION_MODE, dlc=4))
        self.assertTrue(f.monitor.snapshot()['positionModeRecoveryRequired'])
        self.assertEqual(f.monitor.snapshot()['positionModeRecoveryReason'], 'malformed_mode_control_frame')

    def test_buffered_reset_older_than_mit_cannot_clear_even_if_recent(self):
        f = Fixture(require_position_mode_reset=True)
        f.ready()
        f.clock.now += .1
        f.monitor.observe(f.frame(0x151, self.MIT_MODE))
        f.clock.now += .1
        f.monitor.observe(f.frame(0x150, self.RESET, timestamp=f.clock.time() - .15))
        self.assertTrue(f.monitor.snapshot()['positionModeRecoveryRequired'])
        self.assertIsNone(f.monitor.snapshot()['lastModeResetAt'])

    def test_feedback_gap_stays_closed_after_fresh_feedback_resumes(self):
        for sample_during_gap in (False, True):
            with self.subTest(sample_during_gap=sample_during_gap):
                f = Fixture(require_position_mode_reset=True)
                f.ready()
                f.monitor.observe(f.frame(0x150, self.RESET))
                reset_at = f.clock.time()
                f.clock.now += .6
                if sample_during_gap:
                    self.assertTrue(f.monitor.snapshot()['positionModeRecoveryRequired'])
                f.ready()
                health = f.monitor.snapshot()
                self.assertTrue(health['feedbackReady'])
                self.assertTrue(health['positionModeRecoveryRequired'])
                self.assertEqual(health['lastModeResetAt'], reset_at)
                self.assertFalse(f.monitor.enable_verified()['success'])

    def test_command_traffic_does_not_keep_dead_feedback_connection_authoritative(self):
        f = Fixture(require_position_mode_reset=True)
        f.ready()
        f.monitor.observe(f.frame(0x150, self.RESET))
        for _ in range(3):
            f.clock.now += .2
            f.monitor.observe(f.frame(0x151, self.POSITION_MODE))
        self.assertTrue(f.monitor.snapshot()['positionModeRecoveryRequired'])

    def test_explicit_connection_loss_clears_feedback_and_requires_another_reset(self):
        f = Fixture(require_position_mode_reset=True)
        f.ready()
        f.monitor.observe(f.frame(0x150, self.RESET))
        f.monitor.mark_connection_lost()
        self.assertFalse(f.monitor.snapshot()['feedbackReady'])
        f.ready()
        self.assertTrue(f.monitor.snapshot()['positionModeRecoveryRequired'])
        f.clock.now += .01
        f.monitor.observe(f.frame(0x150, self.RESET))
        self.assertFalse(f.monitor.snapshot()['positionModeRecoveryRequired'])

    def test_fresh_teach_status_rearms_and_normal_status_does_not_clear(self):
        for data in (bytes([2, 0, 1, 0, 0, 0, 0, 0]), bytes([1, 0, 1, 1, 0, 0, 0, 0])):
            with self.subTest(data=data):
                f = Fixture(require_position_mode_reset=True)
                f.ready()
                f.monitor.observe(f.frame(0x150, self.RESET))
                f.monitor.observe(f.frame(0x2A1, data, timestamp=f.clock.time() - 1))
                self.assertFalse(f.monitor.snapshot()['positionModeRecoveryRequired'])
                f.monitor.observe(f.frame(0x2A1, data))
                self.assertTrue(f.monitor.snapshot()['positionModeRecoveryRequired'])
                self.assertEqual(f.monitor.snapshot()['positionModeRecoveryReason'], 'teach_mode_status_observed')
                f.ready()
                f.monitor.observe(f.frame(0x151, self.POSITION_MODE))
                self.assertTrue(f.monitor.snapshot()['positionModeRecoveryRequired'])


@unittest.skipUnless(DRIVER.is_file(), "requires the deployed Piper ROS driver source")
class DriverGateTests(unittest.TestCase):
    def setUp(self):
        self.f = Fixture()
        methods = {'GetEnableFlag', '_health_payload', 'handle_health_service',
                   'handle_enable_verified_service', 'PublishDriverHealth', 'enable_callback',
                   'joint_callback', 'pos_callback'}
        globals_dict = {'time': self.f.clock, 'json': __import__('json'), 'Bool': SimpleNamespace,
                        'TriggerResponse': SimpleNamespace, 'String': SimpleNamespace,
                        'rospy': SimpleNamespace(loginfo=lambda *args: None)}
        cls = extract_class(DRIVER, 'C_PiperRosNode', methods, globals_dict)
        self.node = cls()
        self.node.frame_health = self.f.monitor
        self.node._C_PiperRosNode__enable_flag = True
        self.node._enable_request_started = None
        self.node._enable_state_lock = threading.RLock()
        self.node._last_health_publish = 0.0
        self.node.gripper_exist = True
        self.commands = []
        self.node.piper = SimpleNamespace(
            EnableArm=lambda *args: self.commands.append(('enable', args)),
            DisableArm=lambda *args: self.commands.append(('disable', args)),
            GripperCtrl=lambda *args: self.commands.append(('gripper', args)),
            MotionCtrl_1=lambda *args: self.commands.append(('motion1', args)),
            MotionCtrl_2=lambda *args: self.commands.append(('motion2', args)),
            JointCtrl=lambda *args: self.commands.append(('joint', args)),
            EndPoseCtrl=lambda *args: self.commands.append(('pose', args)))

    def publish_both_command_types(self):
        self.node.joint_callback(SimpleNamespace(position=[0.] * 7))
        self.node.pos_callback(SimpleNamespace(
            x=0., y=0., z=0., roll=0., pitch=0., yaw=0., gripper=0., mode1=0, mode2=0))

    def test_healthy_feedback_permits_actual_joint_and_pose_callbacks(self):
        self.f.ready()
        self.publish_both_command_types()
        self.assertEqual([name for name, _ in self.commands],
                         ['motion2', 'joint', 'gripper', 'motion1', 'motion2', 'pose', 'gripper'])

    def test_controller_fault_blocks_commands_before_motor_enable_clears(self):
        self.f.ready()
        self.assertTrue(self.node.GetEnableFlag())
        # Replay the observed 0x2A1 fault while all six FOC statuses remain 0x40.
        self.f.monitor.observe(self.f.frame(0x2A1, bytes.fromhex('010501000100003f')))
        self.assertTrue(self.f.monitor.snapshot()['allMotorsEnabled'])
        self.publish_both_command_types()
        self.assertFalse(self.node.GetEnableFlag())
        self.assertEqual(self.commands, [], 'fault rejection must not send hold, disable, or mode commands')
        self.f.ready()
        self.publish_both_command_types()
        self.assertFalse(self.node.GetEnableFlag(), 'a later healthy frame must not restore cleared permission')
        self.assertEqual(self.commands, [])

    def test_stale_nonmotor_feedback_blocks_commands_with_fresh_enabled_motors(self):
        self.f.ready()
        self.f.clock.now += .6
        for index in range(1, 7):
            self.f.motor(index)
        health = self.f.monitor.snapshot()
        self.assertTrue(health['allMotorsEnabled'])
        self.assertFalse(health['feedbackReady'])
        self.publish_both_command_types()
        self.assertFalse(self.node.GetEnableFlag())
        self.assertEqual(self.commands, [])

    def test_pending_enable_ack_requires_fault_free_complete_feedback(self):
        bad_frames = {
            'controller_fault': (0x2A1, bytes.fromhex('010501000100003f'), {}),
            'negative_gripper': (0x2A8, (-7200).to_bytes(4, 'big', signed=True)
                                 + bytes([0, 0, 0x40, 0]), {}),
            'malformed_joint': (0x2A5, bytes(8), {'dlc': 4}),
        }
        for label, (can_id, data, changes) in bad_frames.items():
            with self.subTest(label=label):
                self.setUp()
                self.f.ready()
                self.f.clock.now += .1
                self.node.enable_callback(SimpleNamespace(data=True))
                self.commands.clear()
                self.f.clock.now += .01
                self.f.ready()  # All six motor acknowledgements are after the request.
                self.f.monitor.observe(self.f.frame(can_id, data, **changes))
                self.assertTrue(self.f.monitor.snapshot()['allMotorsEnabled'])
                self.assertFalse(self.node.GetEnableFlag())
                self.publish_both_command_types()
                self.assertEqual(self.commands, [])

    def test_required_position_mode_recovery_blocks_commands_and_pending_ack(self):
        for pending in (False, True):
            with self.subTest(pending_ack=pending):
                self.setUp()
                self.f.monitor = PiperFrameHealth(
                    'can_left', clock=self.f.clock.monotonic, wall=self.f.clock.time,
                    require_position_mode_reset=True)
                self.node.frame_health = self.f.monitor
                self.f.ready()
                if pending:
                    self.f.clock.now += .1
                    self.node.enable_callback(SimpleNamespace(data=True))
                    self.commands.clear()
                    self.f.clock.now += .01
                    self.f.ready()
                health = self.f.monitor.snapshot()
                self.assertTrue(health['allMotorsEnabled'])
                self.assertTrue(health['positionModeRecoveryRequired'])
                self.assertFalse(self.node.GetEnableFlag())
                self.publish_both_command_types()
                self.assertEqual(self.commands, [])

    def test_real_disabled_or_stale_feedback_clears_cached_permission(self):
        self.f.ready()
        self.assertTrue(self.node.GetEnableFlag())
        self.f.motor(3, 0)
        self.assertFalse(self.node.GetEnableFlag())
        self.f.motor(3)
        self.assertFalse(self.node.GetEnableFlag(), 'fresh enabled feedback must not silently rearm')
        response = self.node.handle_enable_verified_service(None)
        self.assertTrue(response.success)
        self.assertTrue(self.node.GetEnableFlag())
        self.f.clock.now += .6
        self.assertFalse(self.node.GetEnableFlag())
        self.assertEqual(self.commands, [])

    def test_disabled_service_refuses_without_any_sdk_actuator_call(self):
        self.f.ready(0)
        response = self.node.handle_enable_verified_service(None)
        self.assertFalse(response.success)
        self.assertEqual(self.commands, [])
        self.assertFalse(self.node.GetEnableFlag())

    def test_verified_service_rechecks_complete_health_before_acknowledgement(self):
        changes = [dict(driverEnableFlag=False), dict(feedbackReady=False),
                   dict(faults=['arm_status:5']), dict(motorFaults=['motor_1:driver_error']),
                   dict(positionModeRecoveryRequired=True)]
        for change in changes:
            with self.subTest(change=change):
                self.setUp()
                self.f.ready()
                self.assertTrue(self.f.monitor.enable_verified()['success'])
                second_health = self.f.monitor.snapshot(True)
                second_health.update(change)
                self.node._health_payload = lambda: second_health
                result = self.node.handle_enable_verified_service(None)
                self.assertFalse(result.success)
                payload = __import__('json').loads(result.message)
                self.assertEqual(payload['code'], 'enable_feedback_changed')
                self.assertFalse(payload['commandsSent'])
                self.assertEqual(self.commands, [])

    def test_legacy_request_waits_for_post_request_feedback_from_every_motor(self):
        self.f.ready()
        self.f.clock.now += .1
        self.node.enable_callback(SimpleNamespace(data=True))
        self.assertFalse(self.node.GetEnableFlag())
        for index in range(1, 6):
            self.f.motor(index)
        self.assertFalse(self.node.GetEnableFlag())
        self.f.motor(6)
        self.assertTrue(self.node.GetEnableFlag())

    def test_health_service_and_10hz_topic_are_read_only(self):
        self.f.ready()
        sent = []
        self.node.health_pub = SimpleNamespace(publish=sent.append)
        response = self.node.handle_health_service(None)
        self.assertTrue(response.success)
        self.node.PublishDriverHealth()
        self.node.PublishDriverHealth()
        self.f.clock.now += .11
        self.node.PublishDriverHealth()
        self.assertEqual(len(sent), 2)
        self.assertEqual(self.commands, [])
        payload = __import__('json').loads(sent[0].data)
        self.assertTrue(payload['allMotorsEnabled'])
        self.assertTrue(payload['driverEnableFlag'])


if __name__ == '__main__':
    unittest.main()
