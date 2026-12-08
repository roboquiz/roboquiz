"""No hardware: prepared-plan integrity, exclusive ownership, stop and evidence."""
import copy
import hashlib
import json
import os
from pathlib import Path
import tempfile
import threading
from types import SimpleNamespace
import unittest
from unittest.mock import Mock, patch

import numpy as np
from scipy.spatial.transform import Rotation

from tools.agilex_eval_client import managed_dataset_replay as subject
from tools.agilex_eval_client import replay
from tools.agilex_eval_client.piper_ik import PiperIK, PIPER_DEFAULT_LOWER, PIPER_DEFAULT_UPPER
from tools.agilex_eval_client.client import RosActionPublisher
from tools.agilex_eval_client.tests.test_chunk_playback import FakeClock, FakePublisher


Q = [.1, .4, -.5, .1, .2, .1, .01] * 2


def fixture():
    solver = PiperIK(PIPER_DEFAULT_LOWER, PIPER_DEFAULT_UPPER)
    document = {'source': 'mock-t3-id5', 'episode': 0, 'rows': []}
    for index in range(3):
        q = Q[:]; q[0] += index * .001; q[7] -= index * .001
        poses = []
        for offset in (0, 7):
            xyz, rotation = solver.forward(q[offset:offset + 6])
            poses.append(np.r_[xyz, Rotation.from_matrix(rotation).as_quat()].tolist())
        document['rows'].append({'frame': index, 'timeSec': index / 30., 'joint14': q,
                                 'leftPoseXyzXyzw': poses[0], 'rightPoseXyzXyzw': poses[1]})
    observed = replay.recorded_eef20(document['rows'][0]).tolist()
    plan = replay.build_replay_plan(document, start_frame=0, end_frame=2, source='recorded-eef',
                                   measured_joints=Q, observed_eef=observed, time_scale=1.,
                                   control_frequency=50., initial_transition_seconds=4.)
    return document, observed, plan


def files(root):
    document, observed, plan = fixture()
    source = root / 'source.json'; source.write_text(json.dumps(document))
    prepared = json.loads(json.dumps(plan.as_dict()))
    prepared.update(initialObservedEef20=observed,
                    trajectoryFileSha256=hashlib.sha256(source.read_bytes()).hexdigest())
    path = root / 'prepared.json'; path.write_text(json.dumps(prepared))
    return source, path, prepared, plan


def feedback(prepared, clock):
    return SimpleNamespace(snapshot=lambda: {'joint14': Q[:], 'eef20': prepared['initialObservedEef20'],
                                            'capturedAt': clock(),
                                            'poseStamps': {'left': clock(), 'right': clock()}},
                           check_feedback=Mock(), wait_ready=Mock(), close=Mock(),
                           health=SimpleNamespace(feedback_snapshot=lambda: {}),
                           poses={'left': [], 'right': []})


class ManagedReplayTests(unittest.TestCase):
    def test_rebuild_preserves_original_30hz_timestamps_and_rejects_edited_commands(self):
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory); source, path, prepared, plan = files(root)
            rebuilt, _, _, _ = subject.rebuild_prepared_plan(path, source)
            self.assertEqual(len(rebuilt.points), 202)  # 4s*50 + two original 30Hz intervals.
            self.assertAlmostEqual(rebuilt.points[-1].time_from_start, 4 + 2 / 30.)
            prepared['commandSamples'][-1]['positions'][7] += .001
            path.write_text(json.dumps(prepared))
            with self.assertRaisesRegex(ValueError, 'commandSamples'):
                subject.rebuild_prepared_plan(path, source)

    def test_changed_source_or_unreviewed_timing_rejected_before_any_feedback(self):
        for kind in ('source', 'timeScale', 'initialTransitionSeconds', 'targetMode'):
            with self.subTest(kind=kind), tempfile.TemporaryDirectory() as directory:
                root = Path(directory); source, path, prepared, _ = files(root)
                if kind == 'source':
                    source.write_text(source.read_text() + ' ')
                else:
                    prepared[kind] = {'timeScale': 2, 'initialTransitionSeconds': 2,
                                      'targetMode': 'recorded-joint'}[kind]
                    path.write_text(json.dumps(prepared))
                with patch.object(subject, 'PassiveFeedback') as subscriber, \
                        patch.object(subject, 'execute_managed') as executor:
                    rc = subject.main(['--prepared-plan', str(path), '--trajectory-file', str(source),
                                       '--output-dir', str(root / 'out'), '--execute-actions'])
                self.assertEqual(rc, 1)
                subscriber.assert_not_called(); executor.assert_not_called()
                result = json.loads((root / 'out/replay_result.json').read_text())
                self.assertEqual(result['publishedCommandPairs'], 0)

    def test_main_dry_run_rebuilds_before_subscribing_and_never_executes(self):
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory); source, path, prepared, plan = files(root)
            clock = FakeClock(); clock.now = 1000.
            native = feedback(prepared, clock)
            startup = Mock()
            build = Mock(wraps=subject.rebuild_prepared_plan)
            subscribe = Mock(return_value=native)
            startup.attach_mock(build, 'rebuild'); startup.attach_mock(subscribe, 'subscribe')
            with patch.object(subject, 'rebuild_prepared_plan', build), \
                    patch.object(subject, 'PassiveFeedback', subscribe), \
                    patch.object(subject, 'execute_managed') as executor, \
                    patch.object(subject.time, 'time', clock), \
                    patch.object(subject.time, 'monotonic', clock), \
                    patch.object(subject.time, 'sleep', clock.sleep):
                rc = subject.main(['--prepared-plan', str(path), '--trajectory-file', str(source),
                                   '--output-dir', str(root / 'out')])
            self.assertEqual(rc, 0)
            self.assertEqual(startup.mock_calls[0][0], 'rebuild')
            self.assertEqual(startup.mock_calls[1][0], 'subscribe')
            executor.assert_not_called(); native.close.assert_called_once()
            self.assertEqual(json.loads((root / 'out/replay_result.json').read_text())['publishedCommandPairs'], 0)

    def test_managed_start_pose_mismatch_never_constructs_publisher(self):
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory); _, _, prepared, plan = files(root)
            clock = FakeClock(); clock.now = 1000.
            native = feedback(prepared, clock); wrong = native.snapshot(); wrong['joint14'][7] += .03
            native.snapshot = lambda: wrong
            owner = Mock(); publisher = Mock()
            with patch.dict(os.environ, {'ROBOT_EVAL_PACKAGE': str(root), 'ROBOT_EVAL_SESSION_ID': 'mock'}), \
                    self.assertRaisesRegex(ValueError, 'starting joints changed'):
                subject.execute_managed(plan, prepared, root, native, threading.Event(),
                                        publisher_factory=publisher, owner_factory=lambda *a: owner,
                                        clock=clock, wall=clock, sleep=clock.sleep)
            publisher.assert_not_called(); owner.close.assert_called_once()

    def test_guard_rejects_stop_stale_native_and_owner_before_publication(self):
        with tempfile.TemporaryDirectory() as directory:
            clock = FakeClock(); clock.now = 1000.
            stop = threading.Event(); owner = subject.OwnerGuard(directory, 'test', stop, clock=clock)
            owner._checked = clock()
            native = SimpleNamespace(check_feedback=Mock())
            publisher = Mock(); checked = subject.GuardedPublisher(publisher, native, owner)
            stop.set()
            with self.assertRaises(InterruptedError): checked.publish(Q, 'joint')
            stop.clear(); Path(directory, 'STOP').touch()
            with self.assertRaises(InterruptedError): checked.publish(Q, 'joint')
            Path(directory, 'STOP').unlink()
            clock.now += 2.
            with self.assertRaisesRegex(RuntimeError, 'ownership check is stale'): checked.publish(Q, 'joint')
            owner._checked = clock(); native.check_feedback.side_effect = RuntimeError('native stale')
            with self.assertRaisesRegex(RuntimeError, 'native stale'): checked.publish(Q, 'joint')
            publisher.publish.assert_not_called()

    def test_owner_rejects_conflicting_holder_and_wrong_pid(self):
        with tempfile.TemporaryDirectory() as directory:
            state = {'client': {'owned': True, 'running': True, 'pid': -1},
                     'current': {'id': 'test', 'status': 'running', 'packagePath': directory}}
            owner = subject.OwnerGuard(directory, 'test', threading.Event(), status_reader=lambda: state)
            with self.assertRaisesRegex(RuntimeError, 'owned running Client PID'):
                owner.start(timeout=0.)
            self.assertIsNone(owner._thread)

    def test_stop_during_internal_publish_wait_prevents_both_arm_commands(self):
        with tempfile.TemporaryDirectory() as directory:
            clock = FakeClock(); clock.now = 1000.
            stop = threading.Event(); owner = subject.OwnerGuard(directory, 'test', stop, clock=clock)
            owner._checked = clock()
            native = SimpleNamespace(check_feedback=Mock())
            publisher = FakePublisher(clock); publisher._last_published = clock()
            publisher._wait_for_publish_slot = lambda: RosActionPublisher._wait_for_publish_slot(publisher)
            checked = subject.GuardedPublisher(publisher, native, owner)
            def sleep_and_stop(seconds):
                clock.sleep(seconds); stop.set()
            with patch('tools.agilex_eval_client.client.time.monotonic', clock), \
                    patch('tools.agilex_eval_client.client.time.sleep', sleep_and_stop):
                with self.assertRaises(InterruptedError): checked.publish(Q, 'joint')
            self.assertEqual(publisher.arm_commands, [])

    def test_actual_execution_is_double_arm_and_partial_fault_preserves_progress(self):
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory); _, _, prepared, plan = files(root)
            clock = FakeClock(); clock.now = 1000.
            native, publisher = feedback(prepared, clock), FakePublisher(clock)
            # Inject a real existing driver-health gate failure after the first
            # left publication, before the right publication can occur.
            publisher.after_left = lambda: setattr(publisher.health, 'failure', 'injected fault')
            with patch.dict(os.environ, {'ROBOT_EVAL_PACKAGE': str(root), 'ROBOT_EVAL_SESSION_ID': 'mock'}):
                with self.assertRaisesRegex(RuntimeError, 'injected fault') as error:
                    subject.execute_managed(plan, prepared, root, native, threading.Event(),
                        publisher_factory=lambda **k: publisher, owner_factory=lambda *a: Mock(),
                        clock=clock, wall=clock, sleep=clock.sleep)
            self.assertEqual(len(publisher.arm_commands), 1)
            self.assertEqual(error.exception.replay_progress['publishedCommandPairs'], 0)
            self.assertEqual(error.exception.replay_progress['lastPublication']['publishedArms'], ['left'])
            self.assertTrue((root / 'client_trace.jsonl').exists())

    def test_completed_commands_survive_settle_failure(self):
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory); _, _, prepared, plan = files(root)
            clock = FakeClock(); clock.now = 1000.
            native, publisher = feedback(prepared, clock), FakePublisher(clock)
            progress = {'completedSourceFrames': 3, 'publishedCommandPairs': 202, 'elapsedSec': 4.1}
            with patch.dict(os.environ, {'ROBOT_EVAL_PACKAGE': str(root), 'ROBOT_EVAL_SESSION_ID': 'mock'}), \
                    patch.object(subject.replay, 'execute_plan', return_value=progress), \
                    patch.object(subject.replay, 'wait_until', side_effect=RuntimeError('settle health failed')):
                with self.assertRaisesRegex(RuntimeError, 'settle health failed') as error:
                    subject.execute_managed(plan, prepared, root, native, threading.Event(),
                        publisher_factory=lambda **k: publisher, owner_factory=lambda *a: Mock(),
                        clock=clock, wall=clock, sleep=clock.sleep)
            self.assertEqual(error.exception.replay_progress['publishedCommandPairs'], 202)

    def test_metrics_use_native_both_arms_and_keep_initial_transition_separate(self):
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory); _, _, prepared, plan = files(root)
            command = {'ts': 1000., 'action': list(plan.joint_targets[0]), 'modelStep': 0,
                       'completesModelStep': True, 'commandPairPublished': True}
            path = root / 'commands.jsonl'; path.write_text(json.dumps(command) + '\n')
            solver = PiperIK(PIPER_DEFAULT_LOWER, PIPER_DEFAULT_UPPER); poses = {}
            for side, offset in [('left', 0), ('right', 7)]:
                xyz, rotation = solver.forward(command['action'][offset:offset + 6])
                xyz[0] += .003 if side == 'left' else .007
                poses[side] = [{'ts': 1000., 'xyz': xyz.tolist(), 'rotation': rotation.tolist()}]
            report = subject.compute_tracking(plan, path, poses)
            for side, expected in [('left', 3.), ('right', 7.)]:
                comparison = report['arms'][side]['comparisons']['command_fk']
                self.assertAlmostEqual(comparison['overall']['position_mm']['mean'], expected)
                self.assertIn('initial_transition', comparison['by_segment'])
                self.assertFalse(comparison['method']['command_fk_is_measured'])


if __name__ == '__main__':
    unittest.main()
