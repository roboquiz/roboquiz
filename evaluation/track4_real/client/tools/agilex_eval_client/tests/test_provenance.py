import json
import tempfile
import unittest
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import Mock, patch

from tools.agilex_eval_client import run
from tools.agilex_eval_client.client import DriverHealthError
from tools.agilex_eval_client.tests.test_health_interlock import healthy, make_client, make_publisher


def response(inference=1, chunk_index=0):
    return {'type': 'action', 'action': [.01] * 14, 'representation': 'joint', 'action_dim': 14,
            'episodeId': 7, 'inferenceIndex': inference, 'chunkIndex': chunk_index,
            'chunkLength': 50, 'chunkRemaining': 49 - chunk_index,
            'inferenceMetadata': {'inputPrompt': 'Fold the towel.', 'clippedCount': 0}}


class TraceProvenanceTests(unittest.TestCase):
    def run_cli(self, client, steps=1, publisher=None, feedback=None):
        reader = SimpleNamespace(rospy=SimpleNamespace(init_node=Mock()), feedback_evidence=lambda: feedback, read=Mock(
            return_value=({'head': '', 'left_wrist': '', 'right_wrist': ''}, [0.] * 14)))
        with tempfile.TemporaryDirectory() as folder, \
                patch.object(run, 'RosObservationReader', return_value=reader), \
                patch.object(run, 'RosActionPublisher', return_value=publisher), \
                patch.object(run, 'OpenWAMAgilexClient', return_value=client), \
                patch.object(run, '_trace_path', return_value=Path(folder) / 'trace.jsonl'):
            args = ['--uri', 'ws://unused', '--instruction', 'Fold the towel.',
                    '--execution-horizon', str(steps)]
            if publisher is not None:
                args.append('--execute-actions')
            status = run.main(args)
            rows = [json.loads(line) for line in (Path(folder) / 'trace.jsonl').read_text().splitlines()]
        return status, rows

    def test_trace_retains_raw_measured_gripper_next_to_corrected_observation(self):
        client = make_client()
        evidence = {'joint': {'rawJoint14': [0.] * 13 + [-.0003],
            'controlJoint14': [0.] * 14, 'gripperZeroCorrectionsMetres': {'left': 0., 'right': .0003}},
            'eef': None}
        status, rows = self.run_cli(client, feedback=evidence)
        self.assertEqual(status, 0)
        self.assertEqual(rows[0]['state'][13], 0.)
        self.assertEqual(rows[0]['observationFeedback'], evidence)
        self.assertEqual(rows[0]['observationFeedback']['joint']['rawJoint14'][13], -.0003)
        self.assertFalse(rows[0]['commandPublished'])

    def test_each_trace_step_keeps_exact_chunk_identity(self):
        client = make_client()
        responses = [response(1, 0), response(1, 1), response(2, 0)]
        client.transport.predict.side_effect = responses
        status, rows = self.run_cli(client, steps=3)
        self.assertEqual(status, 0)
        self.assertEqual([r['policyResponse']['chunkIndex'] for r in rows], [0, 1, 0])
        self.assertEqual([r['policyResponse']['inferenceIndex'] for r in rows], [1, 1, 2])
        for row, source in zip(rows, responses):
            self.assertEqual(row['policyResponse']['episodeId'], 7)
            self.assertEqual(row['policyResponse']['chunkLength'], 50)
            self.assertEqual(row['policyResponse']['chunkRemaining'], source['chunkRemaining'])
            self.assertEqual(row['inferenceMetadata'], source['inferenceMetadata'])
            self.assertNotIn('action', row['policyResponse'])

    def test_legacy_response_has_no_invented_chunk_or_episode(self):
        client = make_client()
        client.transport.predict.return_value = {'type': 'action', 'action': [0.] * 14}
        status, rows = self.run_cli(client)
        self.assertEqual(status, 0)
        self.assertEqual(rows[0]['policyResponse'], {'type': 'action'})
        self.assertIsNone(rows[0]['inferenceMetadata'])

    def test_partial_publish_failure_records_current_response_not_previous_one(self):
        publisher = make_publisher()
        client = make_client(publisher)
        client.last_response = {'type': 'action', 'episodeId': 999, 'chunkIndex': 49}
        client.transport.predict.return_value = response(3, 4)
        def fault(_message):
            value = healthy()
            value['faults'] = ['arm_status:4']
            publisher.health.update('left', value)
        publisher._joint_left.publish.side_effect = fault
        status, rows = self.run_cli(client, publisher=publisher)
        self.assertEqual(status, 2)
        self.assertEqual(len(rows), 1)
        self.assertEqual(rows[0]['event'], 'client_stopped')
        self.assertTrue(rows[0]['commandPublished'])
        self.assertEqual(rows[0]['publishedArms'], ['left'])
        self.assertEqual(rows[0]['policyResponse']['episodeId'], 7)
        self.assertEqual(rows[0]['policyResponse']['inferenceIndex'], 3)
        self.assertEqual(rows[0]['policyResponse']['chunkIndex'], 4)
        self.assertEqual(rows[0]['inferenceMetadata'], response()['inferenceMetadata'])

    def test_failed_request_clears_previous_response_before_health_check(self):
        publisher = make_publisher()
        client = make_client(publisher)
        client.last_response = response()
        value = healthy()
        value['driverEnableFlag'] = False
        publisher.health.update('left', value)
        with self.assertRaises(DriverHealthError):
            client.predict({})
        self.assertIsNone(client.last_response)
        self.assertIsNone(client.last_action)
        client.transport.predict.assert_not_called()


if __name__ == '__main__':
    unittest.main()
