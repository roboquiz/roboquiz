import unittest

from pyrualean_full.decision_replay.common import ReplayError
from pyrualean_full.decision_replay.transport import validate_response


class ResponseBodyTests(unittest.TestCase):
    def test_http_headers_followed_by_read_timeout_are_not_a_response(self):
        with self.assertRaises(ReplayError):
            validate_response(dict(status=200, error="TimeoutError: The read operation timed out", response=None))

    def test_incomplete_body_cannot_be_accepted_without_transport_error(self):
        for body in (None, {}, {"choices": []}, {"choices": [{"message": None, "finish_reason": "stop"}]}):
            with self.assertRaises(ReplayError):
                validate_response(dict(status=200, error=None, response=body))

    def test_complete_length_limited_response_is_a_real_model_outcome(self):
        choice = dict(message=dict(content="", tool_calls=None), finish_reason="length")
        self.assertEqual(validate_response(dict(status=200, error=None, response=dict(choices=[choice]))), choice)
