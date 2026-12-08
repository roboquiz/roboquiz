"""Offline tests of the real client against fake transports and publishers.

No ROS initialization, sockets, model loading, or hardware commands are used.
"""

import copy
import unittest
from types import SimpleNamespace
from unittest.mock import Mock, patch

from tools.agilex_eval_client import client as client_module
from tools.agilex_eval_client.client import (
    ActionContractError, DriverHealthError, OpenWAMAgilexClient,
)


def chunk_metadata(**changes):
    value = {
        'type': 'pong', 'representation': 'joint', 'action_dim': 14,
        'action_chunk_protocol': 'joint14_chunk_v1', 'action_dt': .1,
        'action_space': 'absolute',
        'action_units': {'joints': 'radians', 'gripper': 'metres'},
    }
    value.update(changes)
    return value


def chunk_response(length=3, **changes):
    value = chunk_metadata(type='action_chunk')
    value.update(actions=[[index / 100.] * 14 for index in range(length)],
                 chunkLength=length, chunkRemaining=0, chunkIndex=0,
                 episodeId=8, inferenceIndex=1,
                 inferenceMetadata={'inputPrompt': 'Fold the towel in half twice.'})
    value.update(changes)
    return value


class SingleRequestTransport:
    """Like the stdlib fallback: predict itself performs just one request."""

    def __init__(self, metadata=None, response=None):
        self.metadata = chunk_metadata() if metadata is None else metadata
        self.response = chunk_response() if response is None else response
        self.ping = Mock(side_effect=lambda: copy.deepcopy(self.metadata))
        self.reset = Mock(return_value={'type': 'reset_ack', 'episodeId': 8})
        self.predict = Mock(side_effect=lambda payload: copy.deepcopy(self.response))
        self.close = Mock()


class OnceCapableTransport(SingleRequestTransport):
    """The persistent transport offers a separate non-retrying operation."""

    def __init__(self, *args, **kwargs):
        super().__init__(*args, **kwargs)
        self.predict_once = Mock(side_effect=lambda payload: copy.deepcopy(self.response))


def make_client(transport=None, *, execute=True, requested='auto'):
    transport = transport or OnceCapableTransport()
    publisher = SimpleNamespace(
        run_checked=Mock(side_effect=lambda operation: operation()),
        publish=Mock(), health=SimpleNamespace(failed=False),
    ) if execute else None
    # Exercise the actual constructor, but replace its transport before any I/O.
    with patch.object(client_module.importlib.util, 'find_spec', return_value=None), \
            patch.object(client_module, '_StdlibPolicyClient', return_value=transport):
        client = OpenWAMAgilexClient(
            'ws://offline.invalid', publisher=publisher,
            execute_actions=execute, action_interface=requested,
        )
    return client, transport, publisher


class ChunkClientContractTests(unittest.TestCase):
    def assert_no_publication(self, publisher):
        publisher.publish.assert_not_called()

    def test_handshake_accepts_absolute_joint14_and_copies_metadata(self):
        client, transport, publisher = make_client()
        self.assertEqual(client.open(), 'joint')
        self.assertTrue(client.supports_action_chunks)
        self.assertEqual(client.server_metadata['action_dt'], .1)
        transport.metadata['action_units']['gripper'] = 'millimetres'
        self.assertEqual(client.server_metadata['action_units']['gripper'], 'metres')
        self.assertEqual(publisher.run_checked.call_count, 1)
        self.assert_no_publication(publisher)

    def test_invalid_bulk_handshake_fails_closed_and_cannot_fetch_chunk(self):
        cases = [
            {'representation': 'eef', 'action_dim': 20},
            {'action_dim': 13}, {'action_dim': None}, {'action_dim': '14'},
            {'action_dim': 14.0}, {'action_space': None}, {'action_space': 'delta'},
            {'action_units': {'joints': 'degrees', 'gripper': 'metres'}},
            {'action_units': {'joints': 'radians', 'gripper': 'normalised'}},
        ]
        cases += [{'action_dt': value} for value in (
            None, True, False, 0, -.1, '0.1', float('nan'), float('inf'))]
        for changes in cases:
            with self.subTest(changes=changes):
                client, transport, publisher = make_client(
                    OnceCapableTransport(metadata=chunk_metadata(**changes)))
                with self.assertRaises(ActionContractError):
                    client.open()
                self.assertFalse(client.supports_action_chunks)
                with self.assertRaises(ActionContractError):
                    client.predict_chunk({})
                transport.predict_once.assert_not_called()
                transport.predict.assert_not_called()
                self.assert_no_publication(publisher)

    def test_missing_bulk_dimension_is_rejected(self):
        metadata = chunk_metadata()
        del metadata['action_dim']
        client, _, publisher = make_client(OnceCapableTransport(metadata=metadata))
        with self.assertRaises(ActionContractError):
            client.open()
        self.assertFalse(client.supports_action_chunks)
        self.assert_no_publication(publisher)

    def test_failed_reopen_revokes_previously_valid_chunk_capability(self):
        client, transport, publisher = make_client()
        client.open()
        self.assertTrue(client.supports_action_chunks)
        transport.metadata['action_space'] = 'delta'
        with self.assertRaises(ActionContractError):
            client.open()
        self.assertFalse(client.supports_action_chunks)
        with self.assertRaises(ActionContractError):
            client.predict_chunk({})
        transport.predict_once.assert_not_called()
        self.assert_no_publication(publisher)

    def test_unsupported_protocol_keeps_legacy_available_but_rejects_bulk(self):
        for protocol in (None, 'joint14_chunk_v2'):
            with self.subTest(protocol=protocol):
                client, transport, publisher = make_client(
                    OnceCapableTransport(metadata=chunk_metadata(action_chunk_protocol=protocol)))
                self.assertEqual(client.open(), 'joint')
                self.assertFalse(client.supports_action_chunks)
                with self.assertRaises(ActionContractError):
                    client.predict_chunk({})
                transport.predict_once.assert_not_called()
                self.assert_no_publication(publisher)

    def test_bulk_prediction_is_read_only_preserves_provenance_and_input(self):
        client, transport, publisher = make_client()
        client.open()
        client.reset()
        payload = {'state': [0.] * 14, 'prompt': 'Fold the towel.',
                   'return_action_chunk': False}
        original = copy.deepcopy(payload)
        result = client.predict_chunk(payload)
        self.assertEqual(payload, original)
        self.assertEqual(transport.predict_once.call_args.args[0],
                         {**payload, 'return_action_chunk': True})
        transport.predict.assert_not_called()
        self.assertEqual(result['episodeId'], 8)
        self.assertEqual(result['inferenceIndex'], 1)
        self.assertEqual(result['chunkLength'], 3)
        self.assertIsNone(client.last_action)
        self.assertEqual(publisher.run_checked.call_count, 3)
        result['inferenceMetadata']['inputPrompt'] = 'changed after response'
        result['actions'][0][0] = 999.
        self.assertEqual(client.last_response['actions'][0][0], 0.)
        self.assertEqual(client.last_response['inferenceMetadata']['inputPrompt'],
                         'Fold the towel in half twice.')
        self.assert_no_publication(publisher)

    def test_invalid_chunk_response_contract_never_publishes(self):
        cases = [
            {'type': 'action'}, {'action_chunk_protocol': 'other'},
            {'representation': 'eef'}, {'action_dim': 20}, {'action_dim': '14'},
            {'action_dim': 14.0},
            {'action_space': 'delta'}, {'action_units': None},
            {'action_units': {'joints': 'radians', 'gripper': 'millimetres'}},
            {'action_dt': .2}, {'action_dt': None}, {'action_dt': '0.1'},
            {'action_dt': float('nan')}, {'action_dt': float('inf')},
            {'chunkLength': 2}, {'chunkLength': 3.0}, {'chunkLength': True},
        ]
        for changes in cases:
            with self.subTest(changes=changes):
                client, _, publisher = make_client(
                    OnceCapableTransport(response=chunk_response(**changes)))
                client.open()
                client.reset()
                with self.assertRaises(ActionContractError):
                    client.predict_chunk({})
                self.assertIsNone(client.last_action)
                self.assert_no_publication(publisher)

    def test_boolean_response_dt_is_rejected_even_when_equal_to_numeric_handshake(self):
        client, _, publisher = make_client(OnceCapableTransport(
            metadata=chunk_metadata(action_dt=1.0),
            response=chunk_response(action_dt=True)))
        client.open()
        client.reset()
        with self.assertRaises(ActionContractError):
            client.predict_chunk({})
        self.assert_no_publication(publisher)

    def test_chunk_rows_must_be_flat_fourteen_finite_real_numbers(self):
        cases = [[], [[0.] * 13], [[0.] * 15], [[[0.] * 7, [0.] * 7]],
                 [[True] * 14], [['0.1'] * 14], [[None] * 14],
                 [[float('nan')] * 14], [[float('inf')] * 14],
                 [[0.] * 14] * 1001]
        for actions in cases:
            with self.subTest(length=len(actions), first=repr(actions[:1])[:100]):
                client, _, publisher = make_client(OnceCapableTransport(
                    response=chunk_response(actions=actions, chunkLength=len(actions))))
                client.open()
                client.reset()
                with self.assertRaises(ActionContractError):
                    client.predict_chunk({})
                self.assert_no_publication(publisher)

    def test_non_object_or_non_list_chunk_response_never_publishes(self):
        cases = [[], 'invalid', {'type': 'error', 'message': 'mode requires reset'},
                 chunk_response(actions=None), chunk_response(actions={'0': [0.] * 14}),
                 chunk_response(actions=tuple([[0.] * 14] * 3))]
        for response in cases:
            with self.subTest(response=repr(response)[:100]):
                client, _, publisher = make_client(OnceCapableTransport(response=response))
                client.open()
                client.reset()
                with self.assertRaises(ActionContractError):
                    client.predict_chunk({})
                self.assert_no_publication(publisher)

    def test_ambiguous_transport_failure_is_not_retried_and_clears_old_response(self):
        client, transport, publisher = make_client()
        client.open()
        client.reset()
        client.last_action = [123.] * 14
        client.last_response = {'episodeId': 'stale'}
        transport.predict_once.side_effect = ConnectionError('reply lost after inference')
        with self.assertRaisesRegex(ConnectionError, 'reply lost'):
            client.predict_chunk({})
        transport.predict_once.assert_called_once()
        transport.predict.assert_not_called()
        self.assertIsNone(client.last_action)
        self.assertIsNone(client.last_response)
        self.assert_no_publication(publisher)

    def test_stdlib_style_transport_without_once_performs_one_request(self):
        client, transport, publisher = make_client(SingleRequestTransport())
        client.open()
        client.reset()
        self.assertEqual(len(client.predict_chunk({})['actions']), 3)
        transport.predict.assert_called_once_with({'return_action_chunk': True})
        self.assert_no_publication(publisher)

    def test_driver_health_failure_blocks_bulk_network_request(self):
        client, transport, publisher = make_client()
        client.open()
        client.reset()
        publisher.run_checked.side_effect = DriverHealthError('left arm fault')
        with self.assertRaisesRegex(DriverHealthError, 'left arm fault'):
            client.predict_chunk({})
        transport.predict_once.assert_not_called()
        transport.predict.assert_not_called()
        self.assert_no_publication(publisher)

    def test_legacy_joint_and_eef_single_step_behavior_is_unchanged(self):
        for mode, dimension in [('joint', 14), ('eef', 20)]:
            with self.subTest(mode=mode):
                action = [0.] * dimension
                client, transport, publisher = make_client(SingleRequestTransport(
                    metadata={'type': 'pong', 'representation': mode},
                    response={'type': 'action', 'action': action}))
                self.assertEqual(client.open(), mode)
                self.assertFalse(client.supports_action_chunks)
                client.reset()
                result = client.predict({'prompt': 'Fold the towel.'})
                self.assertEqual(result['action'], action)
                transport.predict.assert_called_once_with({'prompt': 'Fold the towel.'})
                publisher.publish.assert_called_once_with(action, mode)
                transport.reset.assert_called_once()
                client.close()
                transport.close.assert_called_once()

    def test_dry_run_bulk_does_not_need_publisher_or_driver_health(self):
        client, transport, publisher = make_client(execute=False)
        self.assertIsNone(publisher)
        client.open()
        client.reset()
        self.assertEqual(client.predict_chunk({})['chunkLength'], 3)
        transport.predict_once.assert_called_once()

    def test_bulk_requires_reset_before_first_request(self):
        client, transport, publisher = make_client()
        client.open()
        with self.assertRaisesRegex(ActionContractError, 'reset is required'):
            client.predict_chunk({})
        transport.predict_once.assert_not_called()
        self.assert_no_publication(publisher)

    def test_invalid_reset_ack_cannot_authorize_chunk_after_prior_episode(self):
        cases = [None, [], {}, {'type': 'pong', 'episodeId': 8},
                 {'type': 'reset_ack'}, {'type': 'reset_ack', 'episodeId': True},
                 {'type': 'reset_ack', 'episodeId': '8'},
                 {'type': 'reset_ack', 'episodeId': 8.0}]
        for response in cases:
            with self.subTest(response=response):
                client, transport, publisher = make_client()
                client.open()
                client.reset()
                transport.reset.return_value = response
                with self.assertRaises(ActionContractError):
                    client.reset()
                with self.assertRaisesRegex(ActionContractError, 'reset is required'):
                    client.predict_chunk({})
                transport.predict_once.assert_not_called()
                self.assert_no_publication(publisher)

    def test_chunk_epoch_sequence_and_transfer_boundaries_are_checked(self):
        cases = [{'episodeId': 9}, {'episodeId': '8'}, {'episodeId': 8.0},
                 {'inferenceIndex': 0}, {'inferenceIndex': 2},
                 {'inferenceIndex': True}, {'inferenceIndex': 1.0},
                 {'chunkIndex': 1}, {'chunkIndex': False},
                 {'chunkRemaining': 1}, {'chunkRemaining': False}]
        for changes in cases:
            with self.subTest(changes=changes):
                client, transport, publisher = make_client(
                    OnceCapableTransport(response=chunk_response(**changes)))
                client.open()
                client.reset()
                with self.assertRaisesRegex(ActionContractError, 'episode or sequence changed'):
                    client.predict_chunk({})
                transport.predict_once.assert_called_once()
                self.assert_no_publication(publisher)

    def test_next_chunk_must_have_next_inference_index_without_reusing_old_chunk(self):
        for index in (1, 3):
            with self.subTest(second_index=index):
                client, transport, publisher = make_client()
                client.open()
                client.reset()
                first = client.predict_chunk({})
                self.assertEqual(first['inferenceIndex'], 1)
                transport.response = chunk_response(inferenceIndex=index)
                with self.assertRaisesRegex(ActionContractError, 'episode or sequence changed'):
                    client.predict_chunk({})
                self.assertEqual(transport.predict_once.call_count, 2)
                self.assert_no_publication(publisher)

    def test_ordered_chunks_accept_new_observations_and_reset_restarts_sequence(self):
        client, transport, publisher = make_client()
        client.open()
        client.reset()
        for index in (1, 2, 3):
            transport.response = chunk_response(inferenceIndex=index)
            result = client.predict_chunk({'state': [index / 10.] * 14})
            self.assertEqual(result['inferenceIndex'], index)
        self.assertEqual([call.args[0]['state'][0]
                          for call in transport.predict_once.call_args_list], [.1, .2, .3])
        transport.reset.return_value = {'type': 'reset_ack', 'episodeId': 9}
        client.reset()
        transport.response = chunk_response(episodeId=9, inferenceIndex=1)
        self.assertEqual(client.predict_chunk({})['episodeId'], 9)
        self.assert_no_publication(publisher)


if __name__ == '__main__':
    unittest.main()
