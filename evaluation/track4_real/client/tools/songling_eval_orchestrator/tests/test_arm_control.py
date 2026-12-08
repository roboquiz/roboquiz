import copy
import threading
import unittest
from types import SimpleNamespace

from tools.songling_eval_orchestrator.arm_control import PiperArmController, validate_settings, _vector, _feedback_vector


class FakePlant:
    def __init__(self, follow=True):
        self.now = 10.0
        self.follow = follow
        self.commands = []
        self.controller = PiperArmController()
        c = self.controller
        c._ensure_ros = lambda: None
        c._clock = lambda: self.now
        c._sleep = self.sleep
        c._rospy = SimpleNamespace(Time=SimpleNamespace(now=lambda: self.now))
        c._JointState = lambda: SimpleNamespace(header=SimpleNamespace())
        self.held_target = None
        c._start_keepalive = self.keepalive
        c._samples = {side: {"positions": [0.0] * 7, "received": self.now} for side in ('left', 'right')}
        for side in ('left', 'right'):
            c._publishers[side] = SimpleNamespace(
                get_num_connections=lambda: 1,
                publish=lambda message, arm=side: self.publish(arm, message),
            )

    def keepalive(self, target, cancel, settings):
        if not cancel.is_set():
            self.held_target = copy.deepcopy(target)

    def publish(self, side, message):
        positions = list(message.position)
        self.commands.append((self.now, side, positions))
        if self.follow:
            self.controller._samples[side]['positions'] = list(positions)

    def sleep(self, seconds):
        self.now += seconds
        for sample in self.controller._samples.values():
            sample['received'] = self.now


class ArmControlTest(unittest.TestCase):
    def test_home_projects_small_zero_offsets_without_publishing_out_of_bounds(self):
        from tools.pi05_eval_server.adapter import LOWER, UPPER
        from tools.songling_eval_orchestrator.arm_control import _HOME_JOINT_LOWER, _HOME_JOINT_UPPER
        self.assertEqual(tuple(LOWER[:6]), _HOME_JOINT_LOWER)
        self.assertEqual(tuple(UPPER[:6]), _HOME_JOINT_UPPER)
        plant = FakePlant()
        plant.controller._samples['right']['positions'][1:3] = [-.032, .031]
        settings = validate_settings({'homePose': {'left': [0.] * 7, 'right': [0.] * 7}})
        result = plant.controller.home(settings, threading.Event())
        self.assertTrue(result['success'], result)
        self.assertEqual(result['startFeedback']['right'][1:3], [-.032, .031])
        self.assertEqual(result['startCommand']['right'][1:3], [0., 0.])
        self.assertTrue(plant.commands)
        for _, _, values in plant.commands:
            self.assertTrue(all(lo <= q <= hi for q, lo, hi in zip(values[:6], _HOME_JOINT_LOWER, _HOME_JOINT_UPPER)))

    def test_home_rejects_large_initial_offset_before_any_publication(self):
        plant = FakePlant()
        plant.controller._samples['right']['positions'][1] = -.06
        result = plant.controller.home(self.settings(), threading.Event())
        self.assertFalse(result['success'])
        self.assertIn('exceeds physical bounds', result['error'])
        self.assertEqual(plant.commands, [])

    def settings(self):
        return validate_settings({'homePose': {'left': [.06] * 6 + [.01], 'right': [-.06] * 6 + [.01]}})

    def test_home_uses_continuous_commands_and_confirms_arrival(self):
        plant = FakePlant()
        settings = self.settings()
        result = plant.controller.home(settings, threading.Event())
        self.assertTrue(result['success'], result)
        self.assertTrue(result['arrived'])
        self.assertEqual(result['trajectoryProfile'], 'piper_smoothstep')
        previous = {side: [0.] * 7 for side in ('left', 'right')}
        for _, side, values in plant.commands:
            for index, value in enumerate(values):
                bound = .15 / 20 if index < 6 else .01 / 20
                self.assertLessEqual(abs(value - previous[side][index]), bound + 1e-10)
            previous[side] = values
        self.assertGreater(len(plant.commands), 2)
        self.assertEqual(plant.held_target, result['lastCommand'])

    def test_capture_is_read_only_and_requires_stationary_fresh_feedback(self):
        plant = FakePlant()
        result = plant.controller.capture_home()
        self.assertTrue(result['success'], result)
        self.assertEqual(result['homePose']['source'], 'live_joint_feedback')
        self.assertEqual(plant.commands, [])
        plant.controller._samples['right']['received'] -= 3
        self.assertFalse(plant.controller.capture_home()['success'])
        self.assertEqual(plant.commands, [])

    def test_missing_pose_and_precancelled_home_publish_nothing(self):
        plant = FakePlant()
        self.assertFalse(plant.controller.home({}, threading.Event())['success'])
        cancelled = threading.Event()
        cancelled.set()
        result = plant.controller.home(self.settings(), cancelled)
        self.assertEqual(result['code'], 'arm_home_cancelled')
        self.assertEqual(plant.commands, [])

    def test_unresponsive_arm_times_out_without_unbounded_target_runaway(self):
        plant = FakePlant(follow=False)
        settings = self.settings()
        settings['timeoutSec'] = 5
        result = plant.controller.home(settings, threading.Event())
        self.assertFalse(result['success'])
        self.assertIn('tracking error', result['error'])
        for _, _, values in plant.commands:
            self.assertLessEqual(max(abs(v) for v in values[:6]), settings['maxJointTrackingErrorRad'] + .15 / 20 + 1e-10)

    def test_zero_feedback_glitch_cannot_jump_the_next_command(self):
        plant = FakePlant()
        for sample in plant.controller._samples.values():
            sample['positions'][5] = -.63
        original_sleep = plant.sleep
        def glitch(seconds):
            original_sleep(seconds)
            if len(plant.commands) >= 4:
                for sample in plant.controller._samples.values():
                    sample['positions'][5] = 0.
        plant.controller._sleep = glitch
        result = plant.controller.home(self.settings(), threading.Event())
        self.assertFalse(result['success'])
        self.assertIn('feedback tracking error', result['error'])
        self.assertEqual(result['commandCount'], 2)
        for _, _, command in plant.commands:
            self.assertLess(command[5], -.60)
        self.assertEqual(result['feedbackAtFailure']['left']['positions'][5], 0.)
        self.assertEqual(result['lastCommand']['left'][5], plant.commands[-2][2][5])

    def test_negative_7mm_gripper_aborts_home_and_fallback_keeps_last_command(self):
        plant = FakePlant()
        original_sleep = plant.sleep
        def invalid_gripper(seconds):
            original_sleep(seconds)
            if plant.commands:
                plant.controller._samples['left'] = {
                    'received': plant.now,
                    'error': 'left joint feedback gripper must be between 0 and 0.08 metres; actual=-0.0072 metres',
                    'rawPositions': [0.] * 6 + [-.0072],
                }
        plant.controller._sleep = invalid_gripper
        result = plant.controller.home(self.settings(), threading.Event())
        self.assertFalse(result['success'])
        self.assertIn('-0.0072', result['error'])
        self.assertEqual(result['commandCount'], 1)
        self.assertEqual(result['feedbackAtFailure']['left']['rawPositions'][-1], -.0072)
        # A persistent invalid observation must never become the fallback target.
        plant.follow = False
        hold = plant.controller.hold(target=result['lastCommand'])
        self.assertFalse(hold['stoppedConfirmed'])
        self.assertEqual(hold['targetSource'], 'last_published_home_command')
        self.assertEqual(plant.held_target, result['lastCommand'])
        for _, side, command in plant.commands[2:]:
            self.assertEqual(command, result['lastCommand'][side])

    def test_moving_initial_feedback_prevents_any_home_command(self):
        plant = FakePlant(follow=False)
        def drift(seconds):
            plant.sleep(seconds)
            for sample in plant.controller._samples.values():
                sample['positions'][0] += .05 * seconds
        plant.controller._sleep = drift
        result = plant.controller.home(self.settings(), threading.Event())
        self.assertFalse(result['success'])
        self.assertEqual(result['commandCount'], 0)
        self.assertNotIn('lastCommand', result)
        self.assertEqual(plant.commands, [])

    def test_keepalive_repeats_fixed_target_and_release_is_a_publish_barrier(self):
        import time
        plant = FakePlant()
        c = plant.controller
        c._start_keepalive = PiperArmController._start_keepalive.__get__(c)
        target = {'left': [.03] * 6 + [.02], 'right': [-.02] * 6 + [.01]}
        cancelled = threading.Event()
        c._start_keepalive(target, cancelled, self.settings())
        try:
            deadline = time.monotonic() + 1.
            while len(plant.commands) < 4 and time.monotonic() < deadline:
                time.sleep(.01)
            self.assertGreaterEqual(len(plant.commands), 4)
            # Even a changed feedback vector cannot alter the fixed hold target.
            c._samples['left']['positions'] = [1.] * 6 + [.06]
            time.sleep(.06)
            c.release_hold()
            after_release = len(plant.commands)
            time.sleep(.1)
            self.assertEqual(len(plant.commands), after_release)
            for _, side, command in plant.commands:
                self.assertEqual(command, target[side])
        finally:
            c.release_hold()
            c._keepalive_thread.join(1)

    def test_disconnected_driver_cancels_hold_and_reconnection_never_resumes_it(self):
        import time
        plant = FakePlant()
        c = plant.controller
        c._start_keepalive = PiperArmController._start_keepalive.__get__(c)
        target = {'left': [.01] * 7, 'right': [.01] * 7}
        cancel = threading.Event()
        c._publishers['right'].get_num_connections = lambda: 0
        c._start_keepalive(target, cancel, self.settings())
        try:
            c._keepalive_thread.join(1)
            self.assertTrue(cancel.is_set())
            self.assertIn('disconnected', c._holding_error)
            c._publishers['right'].get_num_connections = lambda: 1
            time.sleep(.06)
            self.assertEqual(plant.commands, [])
        finally:
            c.release_hold()

    def test_motor_enable_requires_fresh_real_driver_state_before_publishing(self):
        plant = FakePlant()
        c = plant.controller
        c.config['armMotion'] = {'requireDriverHealth': True}
        target = {'left': [.01] * 7, 'right': [.01] * 7}
        with self.assertRaisesRegex(RuntimeError, 'missing or stale'):
            c._publish(target)
        good = {'schemaVersion': 1, 'allMotorFeedbackFresh': True, 'feedbackReady': True,
                'allMotorsEnabled': True, 'motorFaults': [], 'driverEnableFlag': True}
        for side in ('left', 'right'):
            c._driver_health[side] = {'received': plant.now, 'value': copy.deepcopy(good)}
        c._driver_health['left']['value']['allMotorsEnabled'] = False
        with self.assertRaisesRegex(RuntimeError, 'not enabled'):
            c._publish(target)
        self.assertEqual(plant.commands, [])
        c._driver_health['left']['value']['allMotorsEnabled'] = True
        self.assertTrue(c._publish(target))
        c._driver_health['right']['received'] -= 1
        with self.assertRaisesRegex(RuntimeError, 'missing or stale'):
            c._publish(target)

    def test_motor_disable_during_home_stops_progress_and_saves_explicit_cause(self):
        plant = FakePlant()
        c = plant.controller
        c.config['armMotion'] = {'requireDriverHealth': True}
        good = {'schemaVersion': 1, 'allMotorFeedbackFresh': True, 'feedbackReady': True,
                'allMotorsEnabled': True, 'motorFaults': [], 'driverEnableFlag': True}
        for side in ('left', 'right'):
            c._driver_health[side] = {'received': plant.now, 'value': copy.deepcopy(good)}
        def disable_after_command(seconds):
            plant.sleep(seconds)
            for health in c._driver_health.values():
                health['received'] = plant.now
                if plant.commands:
                    health['value']['allMotorsEnabled'] = False
        c._sleep = disable_after_command
        settings = self.settings()
        settings['requireDriverHealth'] = True
        result = c.home(settings, threading.Event())
        self.assertFalse(result['success'])
        self.assertIn('not enabled', result['error'])
        self.assertEqual(result['commandCount'], 1)
        self.assertEqual(len(plant.commands), 2)

    def test_enabled_motors_do_not_bypass_required_position_mode_recovery(self):
        plant = FakePlant()
        c = plant.controller
        c.config['armMotion'] = {'requireDriverHealth': True}
        good = {'schemaVersion': 1, 'allMotorFeedbackFresh': True, 'feedbackReady': True,
                'allMotorsEnabled': True, 'motorFaults': [], 'faults': [],
                'driverEnableFlag': True, 'positionModeRecoveryRequired': False}
        for side in ('left', 'right'):
            c._driver_health[side] = {'received': plant.now, 'value': copy.deepcopy(good)}
        c._driver_health['right']['value']['positionModeRecoveryRequired'] = True
        target = {'left': [.01] * 7, 'right': [.01] * 7}
        with self.assertRaisesRegex(RuntimeError, '位置控制初始化未完成'):
            c._publish(target)
        self.assertEqual(plant.commands, [])
        self.assertFalse(c.status()['available'])
        self.assertIn('不会自动执行', c.status()['message'])

    def test_hold_cancels_active_home_and_preserves_grippers(self):
        plant = FakePlant()
        c = plant.controller
        c._samples['left']['positions'][-1] = .04
        c._samples['right']['positions'][-1] = .03
        home_cancel = threading.Event()
        c._active_cancel = home_cancel
        result = c.hold()
        self.assertTrue(home_cancel.is_set())
        self.assertTrue(result['success'], result)
        self.assertFalse(result['hardwareEmergencyStop'])
        self.assertFalse(c._publish({'left': [1.] * 7, 'right': [1.] * 7}, home_cancel))
        for _, side, positions in plant.commands:
            self.assertEqual(positions[-1], .04 if side == 'left' else .03)

    def test_direct_stop_during_home_uses_owned_command_even_if_feedback_zeros(self):
        plant = FakePlant()
        c = plant.controller
        target = {'left': [-.63] * 6 + [.01], 'right': [.2] * 6 + [.02]}
        c._publish(target)
        for sample in c._samples.values():
            sample['positions'] = [0.] * 7
        c._active_cancel = threading.Event()
        result = c.hold()
        self.assertTrue(result['success'])
        self.assertTrue(c._active_cancel.is_set())
        self.assertEqual(result['targetSource'], 'last_published_controller_command')
        for _, side, command in plant.commands:
            self.assertEqual(command, target[side])

    def test_policy_ownership_release_forgets_old_home_target(self):
        plant = FakePlant()
        c = plant.controller
        c._publish({'left': [-.63] * 6 + [.01], 'right': [.2] * 6 + [.02]})
        c._keepalive_cancel = threading.Event()
        c.release_hold()
        for sample in c._samples.values():
            sample['positions'] = [.1] * 6 + [.03]
        result = c.hold()
        self.assertTrue(result['success'])
        self.assertEqual(result['targetSource'], 'stationary_check_of_measured_position')
        self.assertEqual(result['target']['left'], [.1] * 6 + [.03])

    def test_policy_stop_rejects_recent_zero_glitch_before_any_publication(self):
        plant = FakePlant()
        for side in ('left', 'right'):
            plant.controller._feedback_history[side].append({
                'received': plant.now - .005, 'positions': [-.63] * 6 + [.01]})
        result = plant.controller.hold()
        self.assertFalse(result['success'])
        self.assertFalse(result['stoppedConfirmed'])
        self.assertIn('tracking error', result['error'])
        self.assertEqual(plant.commands, [])

    def test_partial_pair_publication_is_recorded_without_inventing_other_arm(self):
        plant = FakePlant()
        def fail(_message):
            raise RuntimeError('right publisher disconnected')
        plant.controller._publishers['right'].publish = fail
        result = plant.controller.home(self.settings(), threading.Event())
        self.assertFalse(result['success'])
        self.assertEqual(result['commandCount'], 0)
        self.assertEqual(list(result['partialCommand']), ['left'])
        self.assertEqual(result['partialCommand']['left'], plant.commands[0][2])
        self.assertNotIn('lastCommand', result)

    def test_stale_feedback_prevents_hold_commands(self):
        plant = FakePlant()
        plant.controller._samples['left']['received'] -= 10
        plant.controller._sleep = lambda seconds: setattr(plant, 'now', plant.now + seconds)
        result = plant.controller.hold()
        self.assertFalse(result['success'])
        self.assertFalse(result['stoppedConfirmed'])
        self.assertEqual(plant.commands, [])

    def test_slow_accumulated_drift_is_not_confirmed_as_stopped_or_captured(self):
        plant = FakePlant(follow=False)
        def drift(seconds):
            plant.sleep(seconds)
            for sample in plant.controller._samples.values():
                sample['positions'][0] += 0.03 * seconds
        plant.controller._sleep = drift
        held = plant.controller.hold()
        self.assertFalse(held['stoppedConfirmed'])
        self.assertFalse(held['success'])
        captured = plant.controller.capture_home()
        self.assertFalse(captured['success'])

    def test_incident_publication_guard_blocks_home_and_hold_even_with_fresh_feedback(self):
        plant = FakePlant()
        def inhibited():
            raise RuntimeError('incident motion inhibit')
        plant.controller.motion_inhibit_check = inhibited
        home = plant.controller.home(self.settings(), threading.Event())
        hold = plant.controller.hold()
        self.assertFalse(home['success'])
        self.assertFalse(hold['success'])
        self.assertIn('incident motion inhibit', home['error'])
        self.assertIn('incident motion inhibit', hold['error'])
        self.assertEqual(plant.commands, [])

    def test_incident_appearing_between_arm_publications_blocks_next_command(self):
        plant = FakePlant()
        def check():
            if plant.commands:
                raise RuntimeError('incident motion inhibit')
        plant.controller.motion_inhibit_check = check
        result = plant.controller.home(self.settings(), threading.Event())
        self.assertFalse(result['success'])
        self.assertEqual(len(plant.commands), 1)
        self.assertEqual(plant.commands[0][1], 'left')

    def test_new_emergency_hold_cancels_older_hold_before_any_more_publications(self):
        plant = FakePlant()
        old_waiting = threading.Event()
        release_old = threading.Event()
        old_result = {}
        def sleep(seconds):
            if threading.current_thread().name == 'older-hold':
                old_waiting.set()
                if not release_old.wait(1):
                    raise RuntimeError('test synchronization timeout')
            plant.sleep(seconds)
        plant.controller._sleep = sleep
        old = threading.Thread(target=lambda: old_result.update(plant.controller.hold()), name='older-hold')
        old.start()
        try:
            self.assertTrue(old_waiting.wait(1))
            for sample in plant.controller._samples.values():
                sample['positions'][:6] = [.1] * 6
            new_start = len(plant.commands)
            newer = plant.controller.hold()
            self.assertTrue(newer['success'], newer)
        finally:
            release_old.set()
            old.join(1)
        self.assertFalse(old.is_alive())
        self.assertFalse(old_result['success'])
        self.assertEqual(old_result['code'], 'arm_hold_superseded')
        for _, _, positions in plant.commands[new_start:]:
            self.assertEqual(positions[:6], [.1] * 6)
        self.assertEqual(plant.controller._last_result, newer)

    def test_invalid_home_units_and_nonfinite_motion_settings_rejected(self):
        settings = self.settings()
        for path, value in (('publishHz', float('nan')), ('timeoutSec', float('inf'))):
            changed = copy.deepcopy(settings)
            changed[path] = value
            with self.assertRaises(ValueError):
                validate_settings(changed)
        settings['homePose']['left'][-1] = 3.557
        with self.assertRaises(ValueError):
            validate_settings(settings)

    def test_out_of_range_gripper_reports_actual_value_without_relaxing_limits(self):
        for value in (-0.000001, 0.080001):
            with self.subTest(value=value):
                with self.assertRaises(ValueError) as caught:
                    _vector([0.] * 6 + [value], 'left joint feedback')
                self.assertIn('between 0 and 0.08 metres', str(caught.exception))
                self.assertIn(f'actual={value!r} metres', str(caught.exception))
        for value in (0., 0.08):
            self.assertEqual(_vector([0.] * 6 + [value], 'homePose.left')[-1], value)

    def test_closed_feedback_offset_is_distinct_from_command_target(self):
        for value in (-.0003, -.001):
            with self.subTest(value=value):
                raw = [.1] * 6 + [value]
                corrected = _feedback_vector(raw, 'right joint feedback')
                self.assertEqual(corrected, [.1] * 6 + [0.])
                self.assertEqual(raw[-1], value)
                with self.assertRaisesRegex(ValueError, 'between 0 and 0.08'):
                    _vector(raw, 'homePose.right')
        for value in (-.001001, -.0072, .080001, float('nan')):
            with self.subTest(value=value), self.assertRaises(ValueError):
                _feedback_vector([.1] * 6 + [value], 'right joint feedback')

    def test_fresh_gripper_range_error_is_not_reported_as_stale(self):
        plant = FakePlant()
        controller = plant.controller
        settings = self.settings()
        settings['requireDriverHealth'] = True
        good = {'schemaVersion': 1, 'allMotorFeedbackFresh': True, 'feedbackReady': True,
                'allMotorsEnabled': True, 'motorFaults': [], 'faults': [], 'driverEnableFlag': True,
                'positionModeRecoveryRequired': False}
        for side in ('left', 'right'):
            controller._driver_health[side] = {'received': plant.now, 'value': copy.deepcopy(good)}
        right = controller._driver_health['right']['value']
        right.update(feedbackReady=False, armStatus={'fresh': True}, joints={'fresh': True},
                     gripper={'fresh': True, 'metres': -.0072})
        with self.assertRaisesRegex(RuntimeError, 'right Piper gripper feedback outside accepted range') as caught:
            controller._assert_driver_ready(settings)
        self.assertNotIn('stale', str(caught.exception))
        self.assertEqual(plant.commands, [])


if __name__ == '__main__':
    unittest.main()
