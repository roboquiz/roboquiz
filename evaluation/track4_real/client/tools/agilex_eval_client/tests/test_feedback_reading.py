import copy
import io
import unittest
from contextlib import redirect_stdout
from types import SimpleNamespace

from tools.agilex_eval_client.run import RosObservationReader
from tools.agilex_eval_client.chunk_playback import execute_chunked_rollout
from tools.agilex_eval_client.tests.test_chunk_playback import (
    FakeClient, FakeClock, FakePublisher, FakeReader, chunk, rows,
)


class FeedbackReadingTests(unittest.TestCase):
    def reader(self, gripper):
        reader = RosObservationReader.__new__(RosObservationReader)
        reader.JointState = object
        reader.PosCmd = object
        messages = {
            '/puppet/joint_' + side: SimpleNamespace(position=[.1] * 6 + [gripper])
            for side in ('left', 'right')}
        messages.update({
            '/puppet/end_pose_euler_' + side: SimpleNamespace(
                x=.1, y=.2, z=.3, roll=0., pitch=0., yaw=0., gripper=gripper)
            for side in ('left', 'right')})
        reader._message = lambda topic, _type: messages[topic]
        return reader, messages

    def test_joint_and_eef_feedback_are_corrected_with_independent_raw_evidence(self):
        for raw in (-.0003, -.001):
            with self.subTest(raw=raw):
                reader, messages = self.reader(raw)
                joints = reader.read_joint_state()
                eef = reader._eef_state()
                self.assertEqual([joints[6], joints[13]], [0., 0.])
                self.assertEqual([eef[9], eef[19]], [0., 0.])
                evidence = reader.feedback_evidence()
                self.assertEqual(evidence['joint']['rawJoint14'][6], raw)
                self.assertEqual(evidence['joint']['controlJoint14'][6], 0.)
                self.assertEqual(evidence['joint']['gripperZeroCorrectionsMetres']['left'], -raw)
                self.assertEqual(evidence['eef']['right'], {'rawGripperMetres': raw,
                    'controlGripperMetres': 0., 'zeroCorrectionMetres': -raw})
                self.assertEqual(messages['/puppet/joint_left'].position[6], raw)
                self.assertEqual(messages['/puppet/end_pose_euler_right'].gripper, raw)
                evidence['joint']['rawJoint14'][6] = 999.
                self.assertEqual(reader.feedback_evidence()['joint']['rawJoint14'][6], raw)

    def test_large_negative_upper_overflow_and_nonfinite_are_not_silently_clipped(self):
        for value in (-.001001, -.0072, .080001, float('nan'), float('inf')):
            for method in ('read_joint_state', '_eef_state'):
                with self.subTest(value=value, method=method):
                    reader, _ = self.reader(value)
                    with self.assertRaises(ValueError):
                        getattr(reader, method)()

    def test_bulk_and_step_trace_both_preserve_raw_before_command_interpolation(self):
        clock = FakeClock()
        reader = FakeReader(states=[[0.] * 14])
        evidence = {'joint': {'rawJoint14': [0.] * 13 + [-.0003],
            'controlJoint14': [0.] * 14, 'gripperZeroCorrectionsMetres': {'left': 0., 'right': .0003}},
            'eef': None}
        reader.feedback_evidence = lambda: copy.deepcopy(evidence)
        client = FakeClient([chunk(length=1)], clock)
        publisher = FakePublisher(clock)
        trace, commands, chunks = io.StringIO(), io.StringIO(), io.StringIO()
        with redirect_stdout(io.StringIO()):
            completed = execute_chunked_rollout(client, reader, publisher, trace, commands,
                instruction='Fold.', max_steps=1, control_frequency=10,
                chunk_trace=chunks, clock=clock, wall=clock, sleep=clock.sleep)
        self.assertEqual(completed, 1)
        self.assertEqual(rows(trace)[0]['observationFeedback'], evidence)
        received = next(row for row in rows(chunks) if row['event'] == 'inference_chunk_received')
        self.assertEqual(received['observationFeedback'], evidence)
        self.assertEqual(received['state'][13], 0.)
        self.assertFalse(received['commandPublished'])
        self.assertEqual(received['observationFeedback']['joint']['rawJoint14'][13], -.0003)


if __name__ == '__main__':
    unittest.main()
